"""仅使用 Python 标准库，从网页公开的同源入口验收全链路。"""

import hashlib
import io
import json
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request
from zipfile import ZipFile

HTTP = build_opener(ProxyHandler({}))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def request(home, route, method="GET", data=None, status=200, raw=False):
    headers = {}
    if isinstance(data, dict):
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode()
    elif data is not None:
        headers["Content-Type"] = "application/octet-stream"
    try:
        with HTTP.open(Request(home + route, method=method, data=data, headers=headers), timeout=100) as r:
            require(r.status == status, f"{route} 返回 {r.status}，预期 {status}")
            body = r.read()
    except HTTPError as exc:
        raise RuntimeError(f"{method} {route} 返回 HTTP {exc.code}") from exc
    return body if raw else json.loads(body)


def ready(home, expected_modes=("2d",)):
    html = request(home, "/", raw=True)
    require(b'id="app"' in html and b'/assets/' in html, "未加载 Vue 生产构建")
    require(request(home, "/api/health").get("service") == "backend", "后端代理异常")
    require(request(home, "/model/health").get("model_ready") is True, "模型权重未加载")
    info = request(home, "/api/inference/info")
    require(info["channels"] == ["t1","t1ce","t2","flair"] and info["size"] == 224,
            "模型通道或输入尺寸不符")
    modes = info.get("modes") or []
    missing = [mode for mode in expected_modes if mode not in modes]
    require(not missing, f"模型服务未加载预期模式 {', '.join(missing)}，请检查 model 日志与权重校验记录。")
    print(f"[OK] Vue + Spring Boot + {info['model']} ({info['device']}) · {', '.join(modes)}", flush=True)


def upload(home, sample, expected_modes=("2d",)):
    """只用于独立临时项目。空库检查避免把测试病例写入已有业务库。"""
    ready(home, expected_modes)
    require(request(home, "/api/cases") == [], "验收环境不是空库，已停止写入")
    dicom = request(home, "/api/dicom/demo", raw=True)
    index_end = 4 + int.from_bytes(dicom[:4], "little")
    series = json.loads(dicom[4:index_end])["series"]
    require([len(s["slices"]) for s in series] == [9,9] and len(dicom)-index_end == 18*320*320*2,
            "DICOM 示例的序列或像素数异常")
    print("[OK] 空数据库，DICOM 两个序列共 18 层", flush=True)
    case = request(home, "/api/cases", "POST", {"alias":"部署验收"}, 201)
    path = "/api/cases/" + case["id"]
    task = request(home, path+"/scans", "POST", sample.read_bytes(), 202)
    scan = task["scan_id"]
    deadline, last = time.monotonic()+330, None
    while time.monotonic() < deadline:
        item = request(home, path)
        state = next(s for s in item["scans"] if s["id"] == scan)
        if last != state["state"]:
            last = state["state"]
            print("  ", last, flush=True)
        if last == "COMPLETED":
            break
        require(last != "FAILED", state.get("message") or "推理失败")
        time.sleep(.6)
    else:
        raise RuntimeError("检查等待超时")
    report = request(home, "/api/reports/"+scan)
    require(report["case_id"] == case["id"] and report["scan_id"] == scan, "报告归属不匹配")
    require(report["total"] == state["total"] == state["completed"] > 0, "未完成全部切片")
    require("不用于临床诊断" in report["conclusion"], "报告缺少辅助提示声明")
    if report["reference_state"] == "scored":
        dice, iou = report["dice"], report["iou"]
        require(0 <= dice <= 1 and 0 <= iou <= 1 and abs(dice-2*iou/(1+iou)) < 1e-6,
                "Dice 和 IoU 关系异常")
    else:
        require(report["dice"] is None and report["iou"] is None, "无有效标注却返回了评分")
    saved = request(home, "/api/reports/"+scan+"/review", "PUT", {"review":"重建后核对"})
    require(saved["review"] == "重建后核对" and saved["conclusion"] == report["conclusion"],
            "备注未保存或覆盖模型输出")
    print("[OK] 上传、分割、出报告和保存备注", flush=True)
    return saved


def verify_files(home, sample, report):
    """重建前后各读取一次，核对原始文件、二值掩码及灰度预览。"""
    scan = report["scan_id"]
    path = "/api/cases/" + report["case_id"] + "/scans/" + scan
    require(request(home, "/api/reports/"+scan) == report, "重建后的报告发生变化")
    require(request(home, path+"/image", raw=True) == sample.read_bytes(), "下载的原始影像有变化")
    mask = request(home, path+"/mask", raw=True)
    with ZipFile(io.BytesIO(mask)) as z:
        require(z.testzip() is None and {"mask.npy","z_index.npy","threshold.npy"} <= set(z.namelist()),
                "预测掩码文件异常")
    blob = request(home, path+"/preview", raw=True)
    end = 4 + int.from_bytes(blob[:4], "little")
    header = json.loads(blob[4:end])
    size, count = header["size"], report["total"]
    area = size*size
    bits = memoryview(blob)[end+4*count*area:]
    require(size == 224 and len(bits) == count*area//8 and len(header["z"]) == count,
            "回放尺寸与报告不符")
    per_slice = [int.from_bytes(bits[i:i+area//8],"big").bit_count()
                 for i in range(0,len(bits),area//8)]
    require(per_slice == header["counts"] and sum(per_slice) == report["foreground"]
            and sum(c>0 for c in per_slice) == report["positive_slices"]
            and max(per_slice) == report["peak_pixels"] == per_slice[header["z"].index(report["peak_z"])],
            "回放与报告的前景计数不符")
    print("[OK] 影像、掩码、回放与报告一致", flush=True)
    return hashlib.sha256(mask).digest(), hashlib.sha256(blob).digest()


def exercise(start, sample, expected_modes=("2d",)):
    # 先完整停止服务，再用同一对临时数据卷重新创建服务。
    with start(True) as home:
        report = upload(home, sample, expected_modes)
        before = verify_files(home, sample, report)
    with start(False) as home:
        ready(home, expected_modes)
        require(verify_files(home, sample, report) == before, "重建后掩码或回放内容发生变化")
    result = {k:report[k] for k in ("model","epoch","threshold","total","foreground","peak_z","dice","iou")}
    print("[OK] 重新部署后原始输入、预测、报告和复核备注均保留", flush=True)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result
