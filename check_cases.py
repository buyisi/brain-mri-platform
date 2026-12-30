"""通过真实的 Java HTTP 接口检查 MySQL、FastAPI 和保存的报告。由 case_server.py 调用。"""

from io import BytesIO
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request

import numpy as np

from dev import ROOT, HTTP

BASE = "http://127.0.0.1:8080/api"


def call(path, method="GET", body=None, code=200, binary=False):
    headers = {}
    if isinstance(body, dict):
        headers["Content-Type"] = "application/json"
        body = json.dumps(body).encode()
    elif body is not None:
        headers["Content-Type"] = "application/octet-stream"
    request = Request(BASE + path, data=body, method=method, headers=headers)
    try:
        reply = HTTP.open(request, timeout=45)
    except HTTPError as exc:
        reply = exc
    with reply:
        value = reply.read()
        assert reply.status == code, (method, path, reply.status, value[:280])
        if code >= 400:
            return
        assert "no-store" in reply.headers["Cache-Control"]
        return value if binary else json.loads(value)


def wait(path, scan, expected="COMPLETED"):
    deadline = time.monotonic() + 180
    seen = []
    while time.monotonic() < deadline:
        record = call(path)
        study = next(s for s in record["scans"] if s["id"] == scan)
        if not seen or seen[-1] != study["state"]:
            seen.append(study["state"])
        if study["state"] in ("COMPLETED", "FAILED"):
            assert study["state"] == record["state"] == expected, study
            print("[OK]", " -> ".join(seen), flush=True)
            return study
        time.sleep(.15)
    raise RuntimeError("等待报告超时")


def check_report(path, scan):
    report = call("/reports/" + scan)
    assert report["case_id"] == path.split("/")[-1]
    active = call("/inference/info")
    assert report["model"] == active["model"] and report["epoch"] == active["epoch"]
    assert report["threshold"] == active["threshold"] == .5
    assert report["reference_state"] == "scored"
    demo = sorted((ROOT / "outputs/step3/test").glob("case-*.npz"))[0]
    url = f"{path}/scans/{scan}/"
    assert call(url + "image", binary=True) == demo.read_bytes()
    with np.load(demo) as data, np.load(BytesIO(call(url+"mask", binary=True))) as saved:
        y, pred = data["mask"].astype(bool), saved["mask"].astype(bool)
        assert np.array_equal(data["z_index"], saved["z_index"])
        assert pred.shape == y.shape and pred.sum() == report["foreground"]
        assert np.count_nonzero(pred.any(axis=(1, 2))) == report["positive_slices"]
        intersection = (pred & y).sum()
        assert np.isclose(report["dice"], 2*intersection/(pred.sum()+y.sum()))
        assert np.isclose(report["iou"], intersection/(pred | y).sum())
        assert pred.sum(axis=(1, 2)).max() == report["peak_pixels"]
        # 逐像素检查保存后的预览，包括有参考标注但预测与标注不重合的层。
        sys.path.insert(0, str(ROOT / "model-service"))
        from mri_arrays import grayscale
        blob = call(url+"preview", binary=True)
        end = 4 + int.from_bytes(blob[:4], "little")
        header = json.loads(blob[4:end])
        assert header["z"] == data["z_index"].tolist() and header["threshold"] == report["threshold"]
        assert header["counts"] == pred.sum(axis=(1, 2)).tolist()
        gray = np.frombuffer(blob, np.uint8, 4 * pred.size, offset=end).reshape(len(pred), 4, 224, 224)
        assert np.array_equal(gray, grayscale(data["images"]))
        bits = np.frombuffer(blob, np.uint8, offset=end + gray.size)
        assert np.array_equal(np.unpackbits(bits).reshape(pred.shape), pred)
        print("[OK] Preview: all 4 channels, original Z and mask match persisted scan", flush=True)
    print("[OK] Persisted masks and metrics:", report["total"], report["foreground"],
          round(report["dice"], 4), round(report["iou"], 4), flush=True)
    return report


def verify(phase, receipt):
    with HTTP.open("http://127.0.0.1:8080/step7.html", timeout=10) as page:
        source = ROOT / "backend/src/main/resources/static/step7.html"
        assert page.read().decode("utf8").splitlines() == source.read_text(encoding="utf8").splitlines()
    if phase == "restart":
        old = json.loads(receipt.read_text(encoding="utf8"))
        path, scan = old["path"], old["scan"]
        record = call(path)
        assert len(record["scans"]) == 3 and record["alias"] == "演示 A"
        assert record["state"] == "COMPLETED"
        assert check_report(path, scan) == old["report"]
        assert call("/reports/" + record["latest_scan"])["dice"] is None
        wait(old["pending_path"], old["pending_scan"])
        check_report(old["pending_path"], old["pending_scan"])
        print("[OK] Pending work completed after restart")
        print("[OK] Cases, scan history, files, metrics and review survived full restart")
        return
    assert call("/cases") == []
    call("/cases", "POST", {"alias": " "}, 400)
    record = call("/cases", "POST", {"alias": "示例"}, 201)
    assert record["state"] == "EMPTY" and not record["scans"]
    path = "/cases/" + record["id"]
    call(path, "PUT", {"alias":"演示 A", "notes":"公开数据"})
    assert len(call("/cases?q=A")) == 1
    call(path + "/scans", "POST", b"wrong", 400)
    result = call(path + "/demo", "POST", code=202)
    scan = result["scan_id"]
    assert result["state"] == "QUEUED"
    wait(path, scan)
    before = check_report(path, scan)
    report = call("/reports/" + scan + "/review", "PUT", {"review":"已核对层号和掩码"})
    assert report["review"] and before["conclusion"] == report["conclusion"]
    call("/cases/"+"0"*32+"/scans/"+scan+"/mask", code=404)
    call("/cases/"+"0"*32+"/scans/"+scan+"/preview", code=404)
    call(path+"/scans/"+scan+"/retry", "POST", code=409)
    call(path+"/archive?archived=true", "PUT")
    assert not call("/cases") and len(call("/cases?archived=true")) == 1
    call(path, "PUT", {"alias":"不应修改"}, 409)
    call(path+"/archive?archived=false", "PUT")
    bad = BytesIO()
    np.save(bad, np.zeros((16, 16), dtype="float32"))
    failed = call(path+"/scans", "POST", bad.getvalue(), 202)["scan_id"]
    assert wait(path, failed, "FAILED")["message"]
    call("/reports/"+failed, code=404)
    call(path+"/scans/"+failed+"/retry", "POST", code=202)
    wait(path, failed, "FAILED")
    # 同一病例增加一次不带标签的检查，确认不借用旧报告的指标。
    src = sorted((ROOT / "outputs/step3/test").glob("case-*.npz"))[0]
    buf = BytesIO()
    with np.load(src) as f:
        x = f["images"]
        np.save(buf, x[len(x)//2])
    single = call(path+"/scans", "POST", buf.getvalue(), 202)["scan_id"]
    wait(path, single)
    single_report = call("/reports/"+single)
    assert single_report["total"] == 1 and single_report["reference_state"] == "absent"
    assert single_report["dice"] is None and single_report["iou"] is None
    assert call("/reports/"+scan) == report
    print("[OK] Create, update, search, archive, restore, failed input, retry and unlabeled case")
    # 观察到后台领取任务后就结束首轮服务，验证新进程会恢复该检查。
    other = call("/cases", "POST", {"alias":"重启恢复检查"}, 201)
    pending_path = "/cases/" + other["id"]
    pending_scan = call(pending_path + "/demo", "POST", code=202)["scan_id"]
    receipt.write_text(json.dumps(dict(path=path,scan=scan,report=report,
                                       pending_path=pending_path,pending_scan=pending_scan)), encoding="utf8")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = call(pending_path)["state"]
        if state != "QUEUED":
            print("[OK] State immediately before shutdown:", state, flush=True)
            break
        time.sleep(.04)


if __name__ == "__main__":
    verify(sys.argv[1], Path(sys.argv[2]))
