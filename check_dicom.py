"""在临时 MySQL 和本机 Vite 代理上验证 DICOM 导入，禁止指向实际病例库。"""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4

import pydicom
from pydicom.uid import generate_uid

import dev
from case_server import WEB_PORT

assert WEB_PORT == int(dev.HOME.split(":")[-1].rstrip("/"))
from imaging.demo import sample_files
from imaging.dicom_reader import parse


def call(path, method="GET", body=None, expected=200):
    req = Request(dev.HOME + "api/" + path, method=method)
    if body:
        boundary = uuid4().hex
        req.add_header("Content-Type", "multipart/form-data; boundary=" + boundary)
        stream = BytesIO()
        for key, data in body:
            name = '; filename="test.dcm"' if key == "files" else ""
            stream.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"{name}\r\n\r\n'.encode())
            stream.write(data)
            stream.write(b"\r\n")
        stream.write(f"--{boundary}--\r\n".encode())
        req.data = stream.getvalue()
    try:
        reply = dev.HTTP.open(req, timeout=170)
    except HTTPError as e:
        reply = e
    with reply:
        raw = reply.read()
        assert reply.status == expected, (reply.status, expected, raw[:240])
        if expected != 200:
            return
        if reply.headers.get_content_type() == "application/octet-stream":
            assert "no-store" in reply.headers.get("Cache-Control", "")
            return raw
        return json.loads(raw)


def save(files, case="", expected=200):
    fields = [("files", d) for d in files]
    fields.append(("alias", "验收样本".encode()))
    if case:
        fields.append(("caseId", case.encode()))
    return call("dicom/studies", "POST", fields, expected)


def make(ds, **kwargs):
    for name, value in kwargs.items():
        setattr(ds, name, value)
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    stream = BytesIO()
    ds.save_as(stream, enforce_file_format=True)
    return stream.getvalue()


def verify(saved):
    case = "cases/" + saved["case_id"]
    scan = case + "/scans/" + saved["scan_id"]
    item = call(case)
    assert item["state"] == "VIEWABLE" and item["scans"][0]["state"] == "VIEWABLE"
    catalog = call(scan + "/dicom")
    assert catalog["total"] == sum(saved["sizes"]) and "暂不能分割" in catalog["message"]
    assert [len(g["slices"]) for g in catalog["series"]] == saved["sizes"]
    assert all(g["order"] == "geometry" for g in catalog["series"])
    for n, key in enumerate(saved["hashes"]):
        assert sha256(call(scan + "/dicom/" + str(n))).hexdigest() == key
    call("reports/" + saved["scan_id"], expected=404)
    call(scan + "/dicom/9999", expected=404)
    print("[OK] VIEWABLE", saved["sizes"], "sorted pixels match original, no report", flush=True)


def run(phase, folder):
    assert folder.parent == dev.ROOT / ".local" and folder.name.startswith("step11-test-")
    record = folder / "verify.json"
    if phase == "restart":
        saved = json.loads(record.read_text())
        verify(saved)
        case = "cases/" + saved["case_id"]
        assert call(case)["archived"]
        call(case + "/archive?archived=false", "PUT")
        print("[OK] archive persisted and restored after restart")
        subprocess.run(["node","--test","platform/stored.test.cjs"], cwd=dev.FRONTEND, check=True,
                       env={**os.environ, "MRI_STORED_TEST":"1", "MRI_DICOM_FOLDER":saved["sample"]})
        return
    assert call("cases") == []
    sample = Path(os.environ.get("MRI_DICOM_FOLDER") or (folder / "sample"))
    synthetic = [data for _,data in sample_files()]
    if not os.environ.get("MRI_DICOM_FOLDER"):
        sample.mkdir()
        for i,data in enumerate(synthetic):
            (sample / f"{i}.dcm").write_bytes(data)
    real = [p.read_bytes() for p in sorted(sample.glob("*.dcm"), reverse=True)]
    assert real
    index, blocks = parse(real)
    saved = save(real + [real[0]])
    saved.update(sample=str(sample), sizes=[], hashes=[])
    for group in index["series"]:
        n = len(group["slices"])
        saved["sizes"].append(n)
        saved["hashes"].append(sha256(b"".join(blocks[:n])).hexdigest())
        del blocks[:n]
    verify(saved)
    origin = folder / "files" / (saved["scan_id"] + ".dicom")
    assert sorted(p.read_bytes() for p in origin.glob("*.dcm")) == sorted(real)
    assert "重复实例" in (origin / "index.json").read_text(encoding="utf8")
    save([real[0]], saved["case_id"], 409)
    ds = pydicom.dcmread(BytesIO(synthetic[0]))
    save([synthetic[0], make(ds, PatientID="WRONG", SOPInstanceUID=generate_uid())], expected=422)
    save([synthetic[0], next(sample_files())[1]], expected=422)
    save([make(ds, Modality="CT")], expected=422)
    save([b"not a DICOM"], expected=422)
    assert len(call("cases")) == 1 and list((folder / "files").iterdir()) == [origin]
    print("[OK] mixed patients/studies, CT, invalid and duplicate study rejected without leftovers", flush=True)
    ds = pydicom.dcmread(BytesIO(synthetic[0]))
    ds.Rows = ds.Columns = 8
    ds.PixelData = bytes(128)
    large = []
    for _ in range(4):
        ds.SeriesInstanceUID = generate_uid()
        for i in range(155):
            large.append(make(ds, SOPInstanceUID=generate_uid(), InstanceNumber=i+1, ImagePositionPatient=[0,0,i]))
    many = save(large)
    scan = "cases/" + many["case_id"] + "/scans/" + many["scan_id"] + "/dicom"
    assert call(scan)["total"] == 620
    call(scan.replace(many["case_id"], saved["case_id"]),expected=404)
    save([make(ds, StudyInstanceUID=generate_uid(), PatientID="OTHER")], many["case_id"], 409)
    save([make(ds, StudyInstanceUID=generate_uid(), PatientID="DEMO-001")], many["case_id"])
    assert len(call("cases/" + many["case_id"])["scans"]) == 2
    call("cases/" + saved["case_id"] + "/archive?archived=true", "PUT")
    save([real[0]],saved["case_id"],409)
    record.write_text(json.dumps(saved))
    print("[OK] 620 images, cross-case isolation, append, archive read-only", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]).resolve())
