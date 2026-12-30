"""在独立、临时的 MySQL 实例测试真实 BraTS 上传、两份预测、GLB 和病例回放。"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile

import httpx
import numpy as np

import case_server
import check_cases
import dev
from training.expanded import RAW, discover

CASE = "BraTS-GLI-00009-001"
OUT = dev.ROOT / "outputs/context-v1"


def submit(mode, files):
    with httpx.Client(trust_env=False, timeout=120) as client:
        response = client.post(check_cases.BASE + "/cases/ai",
                               data=dict(mode=mode, alias=CASE), files=files)
    assert response.status_code == 202, response.text[:300]
    ticket = response.json()
    cid, sid = ticket["case_id"], ticket["scan_id"]
    check_cases.wait("/cases/" + cid, sid)
    return cid, sid


def check_dual(cid, sid):
    call = check_cases.call
    result = call("/reports/" + sid)
    assert result["case_id"] == cid and result["model"].startswith("2.5D")
    assert result["threshold"] == .50 and result["reference_source"] == "seg"
    assert result["reference_state"] == "scored"
    url = f"/cases/{cid}/scans/{sid}/"
    image = call(url+"image", binary=True)
    saved = call(url+"mask", binary=True)
    packet = call(url+"preview", binary=True)
    start = 4 + int.from_bytes(packet[:4], "little")
    meta = json.loads(packet[4:start])
    assert meta["pair"] == sha256(saved).hexdigest()
    with np.load(OUT/(CASE+".npz")) as audit, np.load(BytesIO(saved)) as data:
        assert data["input_sha256"].tobytes() == sha256(image).digest()
        assert data["z_index"].tolist() == audit["z"].tolist() == meta["z"]
        assert result["total"] == len(meta["z"])
        y = audit["reference"]
        bits = np.frombuffer(packet, np.uint8, offset=start + 4 * y.size)
        previews = np.unpackbits(bits).reshape(3, *y.shape)
        assert np.array_equal(previews[2], y)
        assert meta["comparison"]["seg_counts"] == y.sum(axis=(1,2)).tolist()
        assert meta["comparison"]["common"] == (data["mask"] & data["mask2d"]).sum(axis=(1,2)).tolist()
        for index, (key, arm, row) in enumerate([("mask", "candidate", result),
                                                ("mask2d", "base", meta["comparison"])]):
            pred = data[key].astype(bool)
            assert np.array_equal(pred, audit[arm]), (arm, np.count_nonzero(pred != audit[arm]))
            assert np.array_equal(pred, previews[index])
            tp = np.count_nonzero(pred & y)
            assert np.isclose(row["dice"], 2*tp/(pred.sum()+y.sum()))
            assert np.isclose(row["iou"], tp/(pred | y).sum())
            assert np.isclose(row["precision"], tp/pred.sum())
            assert np.isclose(row["recall"], tp/y.sum())
            measurements = meta["measurements"] if not index else row["measurements"]
            assert np.isclose(measurements["volume_ml"], pred.sum()/1000)
            print(arm, round(row["dice"], 5), pred.sum(), flush=True)
        assert result["foreground"] == int(data["mask"].sum())
        assert np.isclose(meta["measurements"]["volume_ml"], result["foreground"]/1000)
    mesh = call(url+"surface", binary=True)
    assert mesh[:4] == b"glTF" and len(mesh) < 20_000_000
    size = int.from_bytes(mesh[12:16], "little")
    extras = json.loads(mesh[20:20+size])["scenes"][0]["extras"]
    assert (extras["case_id"],extras["scan_id"],extras["pair"]) == (cid,sid,meta["pair"])
    assert extras["variant"]=="primary" and extras["voxel_counts"]=={"Tumor":result["foreground"]}
    def geometry(blob):
        n = int.from_bytes(blob[12:16],"little")
        doc = json.loads(blob[20:20+n])
        position = {}
        for obj in doc["meshes"]:
            access = obj["primitives"][0]["attributes"]["POSITION"]
            view = doc["bufferViews"][doc["accessors"][access]["bufferView"]]
            start = n+28+view["byteOffset"]
            position[obj["name"]] = sha256(blob[start:start+view["byteLength"]]).hexdigest()
        return doc["scenes"][0]["extras"], position
    primary = geometry(mesh)[1]
    common = sum(meta["comparison"]["common"])
    two = sum(meta["comparison"]["counts"])
    for variant,counts in [("2d",{"Tumor":two}),
                           ("difference",{"Only2D":two-common,"Only25D":result["foreground"]-common,"Overlap":common})]:
        endpoint = url+"surface?variant="+variant
        blob = call(endpoint,binary=True)
        assert len(blob)<20_000_000 and blob==call(endpoint,binary=True)
        attrs,pos = geometry(blob)
        assert attrs["variant"]==variant and attrs["pair"]==meta["pair"] and attrs["voxel_counts"]==counts
        assert pos["Brain"]==primary["Brain"]
        if variant=="2d":
            assert pos["Tumor"]!=primary["Tumor"]
    call(url+"surface?variant=unknown", code=400)
    print("[OK] distinct 2D, 2.5D and difference GLBs, same brain and original reference",flush=True)
    return image


def main():
    java = dev.prepare_java(False)
    check_cases.BASE = dev.HOME + "api"
    scan = next(c for c in discover(RAW) if c.name == CASE)
    local = dev.ROOT / ".local"
    with tempfile.TemporaryDirectory(prefix="context-test-", dir=local) as tmp:
        folder = Path(tmp).resolve()
        assert folder.parent == local.resolve() and folder.name.startswith("context-test-")
        with case_server.services(java, folder, platform=True):
            info = check_cases.call("/inference/info")
            assert {"2d","25d","compare"} <= set(info["modes"]), info
            cid, sid = submit("compare", [("files",(p.name,p.read_bytes())) for p in scan.files.values()])
            image = check_dual(cid, sid)
            # 单模型只给影像，不带 seg，确认与含参考的预测逐像素相同。
            with np.load(BytesIO(image)) as data:
                buf = BytesIO()
                np.savez_compressed(buf, images=data["images"], z_index=data["z_index"])
            for mode, arm in (("25d","candidate"),("2d","base")):
                case, scan_id = submit(mode, [("files",("image.npz",buf.getvalue()))])
                row = check_cases.call("/reports/" + scan_id)
                assert row["reference_state"] == "absent" and row.get("dice") is None
                blob = check_cases.call(f"/cases/{case}/scans/{scan_id}/mask",binary=True)
                with np.load(BytesIO(blob)) as saved, np.load(OUT/(CASE+".npz")) as reference:
                    assert np.array_equal(saved["mask"],reference[arm]) and "mask2d" not in saved
        with case_server.services(java, folder, platform=True):
            check_dual(cid, sid)
            print("[OK] 2D, 2.5D, comparison, SEG isolation and replay after restart",flush=True)


if __name__=="__main__":
    main()
