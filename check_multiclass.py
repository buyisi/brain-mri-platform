"""独立临时数据库验证网页多类别分割、存档回放和三维模型。"""
import json
import tempfile
from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
from preprocessing.pipeline import convert
import case_server
import check_cases
import dev
from check_context import submit
from training.expanded import RAW, discover

CASE = "BraTS-GLI-00009-001"
OUT = dev.ROOT / "outputs/multiclass-v1"


def validate(folder, case_id, scan_id, expected, y):
    url = f"/cases/{case_id}/scans/{scan_id}/"
    call = check_cases.call
    report = call("/reports/"+scan_id)
    assert "多类别" in report["model"] and report["threshold"] == .50
    assert report["reference_state"] == "scored"
    image = call(url+"image",binary=True)
    mask = call(url+"mask",binary=True)
    with np.load(BytesIO(mask), allow_pickle=False) as saved, np.load(BytesIO(image), allow_pickle=False) as original:
        pred = saved["labels"]
        assert np.array_equal(original["labels"],y)
        assert np.array_equal(saved["mask"],pred>0)
        assert np.array_equal(saved["z_index"],original["z_index"])
        assert np.bincount((4*y+pred).ravel(),minlength=16).reshape(4,4).tolist() == expected["confusion"]
    preview = call(url+"preview",binary=True)
    offset = 4 + int.from_bytes(preview[:4],"little")
    info = json.loads(preview[4:offset])
    regions = info["multiclass"]["regions"]
    assert info["multiclass"]["reference"] == "available"
    assert abs(report["dice"]-expected["regions"]["WT"]["dice"])<1e-6
    for key, actual in regions.items():
        ref = expected["regions"][key]
        assert actual["voxels"] == ref["predicted"]
        assert actual.get("dice") == ref["dice"]
    assert info["measurements"]["volume_ml"] == np.count_nonzero(pred)/1000
    packed = np.frombuffer(preview,dtype=np.uint8,offset=offset+pred.size*4)
    planes = np.unpackbits(packed).reshape(5,*pred.shape)
    assert np.array_equal(planes[1]+2*planes[2],pred)
    assert np.array_equal(planes[3]+2*planes[4],y)
    glb = call(url+"surface",binary=True)
    assert glb[:4] == b"glTF" and len(glb) < 20_000_000
    (folder/"sample.glb").write_bytes(glb)
    (folder/"preview.bin").write_bytes(preview)
    (folder/"report.json").write_text(json.dumps(report),encoding="utf8")
    subprocess.run(["node","platform/multiclass-check.mjs",str(folder)],cwd=dev.FRONTEND,check=True)
    print("[OK] evaluated labels, measurements, GLB and saved result",len(glb),flush=True)
    return pred


def main():
    java = dev.prepare_java(False)
    check_cases.BASE = dev.HOME + "api"
    scan = next(c for c in discover(RAW) if c.name == CASE)
    y = convert(scan,224)[0]["labels"]
    expected = next(r for r in json.loads((OUT/"audit.json").read_text(encoding="utf8"))["results"]
                    if r["case"]==CASE)
    local = dev.ROOT / ".local"
    with tempfile.TemporaryDirectory(prefix="multiclass-test-",dir=local) as tmp:
        folder=Path(tmp).resolve()
        assert folder.parent==local.resolve() and folder.name.startswith("multiclass-test-")
        with case_server.services(java,folder,platform=True):
            info = check_cases.call("/inference/info")
            assert {"2d","25d","compare","multiclass"}<=set(info["modes"]), info
            files = [(k,("files",(p.name,p.read_bytes()))) for k,p in scan.files.items()]
            cid,sid=submit("multiclass",[f for _,f in files])
            pred=validate(folder,cid,sid,expected,y)
            cid2,sid2=submit("multiclass",[f for k,f in files if k!="seg"])
            result=check_cases.call("/reports/"+sid2)
            assert result["reference_state"]=="absent" and result.get("dice") is None
            with np.load(BytesIO(check_cases.call(f"/cases/{cid2}/scans/{sid2}/mask",binary=True))) as data:
                assert np.array_equal(data["labels"],pred)
            print("[OK] identical predictions without seg",flush=True)
        with case_server.services(java,folder,platform=True):
            assert np.array_equal(validate(folder,cid,sid,expected,y),pred)
            print("[OK] persisted after restart",flush=True)


if __name__=="__main__":
    main()
