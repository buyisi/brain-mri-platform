"""无需真实患者影像的 FastAPI 契约测试。真实推理由 check_api.py 核验。"""

from base64 import b64decode
from io import BytesIO
from threading import Event
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

import main
from inference import InputError, read_input, grayscale, reference_metrics
from jobs import TTL

HEADERS = {"Content-Type": "application/octet-stream"}


def pack(images, **extra):
    out = BytesIO()
    np.savez_compressed(out, images=images, **extra)
    return out.getvalue()


class FakeModel:
    info = {"size": 16, "threshold": 0.5, "model": "2D"}

    def __init__(self, *_):
        self.pause = Event()
        self.pause.set()

    def run(self, data, progress):
        x, z = read_input(data, 16)
        progress(0, len(x))
        assert self.pause.wait(timeout=5)
        progress(len(x), len(x))
        return (x[:, 0] > 0).astype(np.uint8), z, grayscale(x)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(main, "Segmenter", FakeModel)
    monkeypatch.setattr(main, "load_context", lambda *args: None)
    monkeypatch.setattr(main, "load_multiclass", lambda *args: None)
    with TestClient(main.app) as client:
        yield client


def post(client, data):
    result = client.post("/inference/jobs", headers=HEADERS, content=data)
    assert result.status_code == 202 and result.headers["cache-control"] == "no-store"
    return "/inference/jobs/" + result.json()["id"]


def wait(client, path, state="succeeded"):
    for _ in range(250):
        result = client.get(path).json()
        if result["state"] == state:
            return result
        time.sleep(.01)
    raise AssertionError(result)


@pytest.mark.parametrize("with_seg", [False, True])
def test_compare_same_job(monkeypatch, with_seg):
    class Other(FakeModel):
        info = dict(FakeModel.info, model="2.5D")
        def run(self, data, progress):
            pred, z, gray = super().run(data, progress)
            return 1 - pred, z, gray

    monkeypatch.setattr(main, "Segmenter", FakeModel)
    monkeypatch.setattr(main, "load_context", lambda *args: Other())
    monkeypatch.setattr(main, "load_multiclass", lambda *args: None)
    x = np.zeros((3, 4, 16, 16), dtype=np.float32)
    x[1, 0, 0, 0] = 1
    label = dict(mask=x[:,0].astype(np.uint8).copy(), seg_source=np.array(1)) if with_seg else {}
    with TestClient(main.app) as client:
        assert "compare" in client.get("/inference/info").json()["modes"]
        reply = client.post("/inference/jobs?mode=compare&evaluate=true",headers=HEADERS,
                            content=pack(x,z_index=[2,3,4],**label))
        assert reply.status_code == 202
        path = "/inference/jobs/" + reply.json()["id"]
        status = wait(client,path)
        assert status["total"] == status["completed"] == 3
        assert status["mode"] == "compare" and status["model"] == "2.5D"
        assert status["reference"]["state"] == ("scored" if with_seg else "absent")
        with np.load(BytesIO(client.get(path+"/mask").content)) as data:
            assert np.array_equal(data["mask2d"], x[:,0])
            assert np.array_equal(data["mask"], 1 - x[:,0])
            assert ("scores2d" in data) == with_seg
            if with_seg:
                assert status["reference"]["dice"] == 0.
                assert data["scores2d"].tolist() == [1.,1.]
        assert "mask2d" in client.get(path+"/slices/1").json()


def test_no_silent_fallback(api):
    for mode, code in [("other",400),("25d",503),("compare",503),("multiclass",503)]:
        assert api.post("/inference/jobs?mode="+mode,headers=HEADERS,content=b"x").status_code == code


@pytest.mark.parametrize("source", ["available", "binary", "absent", "invalid"])
def test_multiclass_uses_images_only(monkeypatch, source):
    class Regional(FakeModel):
        info = dict(FakeModel.info, model="BraTS 多类别分割 · 2D", epoch=2)

        def run(self, data, progress):
            mask, z, gray = super().run(data, progress)
            mask[0, 0, 1:3] = [2, 3]
            return mask, z, gray

    monkeypatch.setattr(main, "Segmenter", FakeModel)
    monkeypatch.setattr(main, "load_context", lambda *args: None)
    monkeypatch.setattr(main, "load_multiclass", lambda *args: Regional())
    x = np.zeros((2, 4, 16, 16), dtype=np.float32)
    x[0, 0, 0, 0] = 1
    y = np.zeros((2, 16, 16), dtype=np.uint8)
    y[0, 0, :3] = [3, 2, 1]
    extra = {} if source == "absent" else dict(mask=(y > 0).astype(np.uint8))
    if source in {"available", "invalid"}:
        extra["labels"] = y
        if source == "invalid":
            y[0, 0, 1] = 4
    with TestClient(main.app) as client:
        assert "multiclass" in client.get("/inference/info").json()["modes"]
        reply = client.post("/inference/jobs?mode=multiclass&evaluate=true", headers=HEADERS,
                            content=pack(x, z_index=[8, 9], **extra))
        assert reply.status_code == 202
        path = "/inference/jobs/" + reply.json()["id"]
        result = wait(client, path)
        assert result["mode"] == "multiclass" and result["threshold"] == .5
        assert result["foreground"] == 3 and result["multiclass"]["reference"] == source
        regions = result["multiclass"]["regions"]
        assert [regions[k]["voxels"] for k in ("NCR", "ED", "ET", "TC")] == [1, 1, 1, 2]
        if source == "available":
            assert result["reference"]["dice"] == 1
            assert [regions[k]["dice"] for k in ("NCR", "ED", "ET", "TC")] == [0, 1, 0, 1]
        else:
            assert all("dice" not in r for r in regions.values())
        with np.load(BytesIO(client.get(path+"/mask").content)) as saved:
            assert saved["labels"][0, 0, :3].tolist() == [1, 2, 3]
            assert np.array_equal(saved["mask"], saved["labels"] > 0)
            assert b64decode(client.get(path+"/slices/0").json()["labels"]) == saved["labels"][0].tobytes()


def test_archive_must_match_whole_tumor():
    from preview import multiclass_labels
    from mri_arrays import region_summary
    labels = np.zeros((1, 16, 16), dtype=np.uint8)
    raw = pack(np.empty(0), labels=labels)
    stats, truth = region_summary(raw, labels)
    assert np.array_equal(truth, labels)
    assert all(r["state"] == "empty" and "dice" not in r for r in stats["regions"].values())
    with pytest.raises(ValueError):
        multiclass_labels(raw, labels + 1)
    with pytest.raises(ValueError):
        multiclass_labels(pack(np.empty(0), labels=labels+4), labels + 1)


def test_full_case_and_masks(api):
    x = np.zeros((3, 4, 16, 16), dtype="float32")
    x[1, 0, 1:4, 2:5] = 1
    # 特意提供相反的标签，确保结果只来自 images。
    path = post(api, pack(x, mask=np.ones((3, 16, 16)), z_index=[5, 7, 9]))
    s = wait(api, path)
    assert s["foreground"] == 9 and s["peak"] == 1 and s["completed"] == 3
    layer = api.get(path + "/slices/1").json()
    assert layer["z"] == 7 and layer["foreground"] == 9
    assert [len(b64decode(s)) for s in layer["gray"]] == [256]*4
    expected = x[:, 0] > 0
    bits = np.unpackbits(np.frombuffer(b64decode(layer["mask"]), dtype=np.uint8))
    assert np.array_equal(bits, expected[1].ravel())
    with np.load(BytesIO(api.get(path + "/mask").content), allow_pickle=False) as saved:
        assert np.array_equal(saved["mask"], expected)
        assert saved["z_index"].tolist() == [5, 7, 9]
        assert set(saved.files) == {"mask", "z_index", "threshold", "input_sha256"}
    assert api.get(path + "/slices/-1").status_code == 404
    assert api.get(path + "/slices/3").status_code == 404


def test_single_npy_and_expiry(api):
    buf = BytesIO()
    np.save(buf, np.zeros((4, 16, 16), dtype=np.float32))
    path = post(api, buf.getvalue())
    s = wait(api, path)
    assert s["total"] == 1 and s["foreground"] == 0
    q = main.queue()
    with q.lock:
        q.items[s["id"]]["finished"] -= TTL + 1
    assert api.get(path).status_code == 404


def test_queued_running_and_busy(api):
    q = main.queue()
    q.segmenter.pause.clear()
    payload = pack(np.zeros((4, 16, 16), dtype="float32"))
    try:
        first = post(api, payload)
        wait(api, first, "running")
        second = post(api, payload)
        assert api.get(second).json()["state"] == "queued"
        assert api.get(second + "/mask").status_code == 409
        assert api.post("/inference/jobs", headers=HEADERS, content=payload).status_code == 429
        assert api.get("/health").json()["model_ready"]
    finally:
        q.segmenter.pause.set()
    wait(api, first)
    wait(api, second)


def test_bad_request_and_failure(api, monkeypatch):
    path = post(api, b"broken")
    assert "NPY" in wait(api, path, "failed")["message"]
    assert api.get(path + "/mask").status_code == 409
    assert api.post("/inference/jobs", content=b"?").status_code == 415
    assert api.post("/inference/jobs", headers=HEADERS).status_code == 400
    monkeypatch.setattr(main, "MAX_BYTES", 4)
    assert api.post("/inference/jobs", content=b"12345", headers=HEADERS).status_code == 413
    assert api.get("/inference/jobs/absent").status_code == 404


@pytest.mark.parametrize("payload", [
    pack(np.zeros((16, 16), dtype="float32")),
    pack(np.zeros((2, 4, 16, 16), dtype="float32"), z_index=[2, 2]),
    pack(np.full((4, 16, 16), np.nan, dtype="float32")),
    pack(np.zeros((4, 16, 16), dtype="float64")),
    pack(np.array(["refuse pickle"], dtype=object)),
    pack(np.zeros((193, 4, 16, 16), dtype="float32")),
])
def test_invalid_payloads(payload):
    with pytest.raises(InputError):
        read_input(payload, 16)


def test_missing_weights(monkeypatch, tmp_path):
    monkeypatch.setenv("MRI_WEIGHTS", str(tmp_path / "missing.pt"))
    with TestClient(main.app) as client:
        assert client.get("/health").json()["model_ready"] is False
        assert client.get("/inference/info").status_code == 503


def test_optional_case_metrics():
    pred = np.zeros((1,16,16), dtype=np.uint8)
    image = np.zeros((1,4,16,16), dtype=np.float32)
    assert reference_metrics(pack(image), pred)["state"] == "absent"
    assert reference_metrics(pack(image,mask=pred), pred)["state"] == "empty"
    assert reference_metrics(pack(image,mask=pred+2), pred)["state"] == "invalid"
    assert reference_metrics(pack(image,mask=pred[0]), pred)["state"] == "invalid"
    truth = pred.copy()
    truth[0,1,:2] = 1
    pred[0,1,1:3] = 1
    result = reference_metrics(pack(image,mask=truth), pred)
    assert result == dict(state="scored", source="mask", dice=.5, iou=1/3,
                          reference_voxels=2, overlap_voxels=1, precision=.5, recall=.5)
    missed = reference_metrics(pack(image, mask=truth, seg_source=np.uint8(1)), np.zeros_like(pred))
    assert missed["source"] == "seg" and missed["precision"] is None
    assert missed["dice"] == missed["iou"] == missed["recall"] == 0
    extra = reference_metrics(pack(image, mask=np.zeros_like(pred)), pred)
    assert extra["recall"] is None and extra["precision"] == 0
    invalid = reference_metrics(pack(image, invalid_seg=np.uint8(1)), pred)
    assert invalid == dict(state="invalid", source="seg")


def test_scoring_does_not_change_prediction(api):
    x = np.zeros((1,4,16,16), dtype=np.float32)
    x[0,0,0,0] = 1
    truth = np.ones((1,16,16), dtype=np.uint8)
    payload = pack(x,mask=truth)
    normal = wait(api,post(api,payload))
    result = api.post("/inference/jobs?evaluate=true", headers=HEADERS, content=payload)
    scored = wait(api,"/inference/jobs/"+result.json()["id"])
    assert normal["foreground"] == scored["foreground"] == 1
    assert "reference" not in normal
    assert scored["reference"]["iou"] == 1/256
