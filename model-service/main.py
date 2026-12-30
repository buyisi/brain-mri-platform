"""仅在本机运行的 FastAPI 推理服务。Java 负责转发输入和结果。"""

import asyncio
import base64
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
import io
import json
from pathlib import Path
import logging
import os
import struct
from threading import BoundedSemaphore
from starlette.concurrency import run_in_threadpool

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response

from inference import ROOT, MAX_BYTES, Segmenter, MulticlassSegmenter
from jobs import Jobs
from training.web_weights import resolve_weights


async def cleanup(queue):
    while True:
        await asyncio.sleep(30)
        queue.expire()


def load_context(base, device):
    folder = Path(os.environ.get("MRI_CONTEXT_DIR", ROOT / "outputs/context-v1"))
    if not (folder / "comparison.json").is_file():
        return None
    lock = json.loads((folder / "locked.json").read_text(encoding="utf8"))
    report = json.loads((folder / "comparison.json").read_text(encoding="utf8"))
    path = folder / "best.pt"
    if (report["locked"] != lock or lock["threshold"] != .5 or report["threshold"] != .5
            or lock["base_sha256"] != sha256(Path(base).read_bytes()).hexdigest()
            or lock["best_sha256"] != sha256(path.read_bytes()).hexdigest()):
        raise ValueError("2.5D 权重与已评估的模型组合不匹配")
    return Segmenter(path, device, context=True)


def load_multiclass(engine):
    folder = Path(os.environ.get("MRI_MULTICLASS_DIR", ROOT / "outputs/multiclass-v1"))
    if not (folder / "comparison.json").is_file():
        return None
    return MulticlassSegmenter(folder, engine.device)


@asynccontextmanager
async def lifespan(app):
    # 单进程只加载一次。权重缺失时保留健康检查和 DICOM 功能。
    try:
        path = resolve_weights(ROOT, os.environ.get("MRI_WEIGHTS"))
        engine = Segmenter(path, os.environ.get("MRI_DEVICE", "auto"))
    except Exception:
        logging.exception("Model unavailable")
        app.state.jobs = None
        yield
        return
    try:
        context = load_context(path, os.environ.get("MRI_DEVICE", "auto"))
    except Exception:
        logging.exception("2.5D unavailable, continuing with 2D")
        context = None
    try:
        multiclass = load_multiclass(engine)
    except Exception:
        logging.exception("Multiclass unavailable, continuing with other models")
        multiclass = None
    app.state.jobs = queue = Jobs(engine, context, multiclass)
    cleaner = asyncio.create_task(cleanup(queue))
    try:
        yield
    finally:
        cleaner.cancel()
        with suppress(asyncio.CancelledError):
            await cleaner
        queue.pool.shutdown(wait=True)


app = FastAPI(title="Brain MRI Model Service", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.middleware("http")
async def no_cache(request: Request, call_next):
    reply = await call_next(request)
    reply.headers["Cache-Control"] = "no-store"
    return reply


@app.get("/health")
def health():
    return dict(service="model-service", status="up", model_ready=app.state.jobs is not None)


def queue():
    if app.state.jobs is None:
        raise HTTPException(503, "模型未就绪，请检查已启用的模型权重和服务环境。")
    return app.state.jobs


@app.get("/inference/info")
def info():
    jobs = queue()
    return dict(jobs.segmenter.info, modes=jobs.modes,
                context_model=jobs.context.info if jobs.context else None,
                multiclass_model=jobs.multiclass.info if jobs.multiclass else None)


@app.post("/inference/jobs", status_code=202)
async def create(request: Request, evaluate: bool = False, mode: str = "2d"):
    """接收二进制 NPZ / NPY 原文。提交后立即返回任务编号，解压和推理在后台执行。"""
    if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
        raise HTTPException(415, "请以 application/octet-stream 提交预处理影像。")
    jobs = queue()
    if mode not in ("2d", "25d", "compare", "multiclass"):
        raise HTTPException(400, "无效的模型选项。")
    if mode not in jobs.modes:
        raise HTTPException(503, "所选模型未就绪，请选择 2D 或检查权重。")
    if not jobs.slots.acquire(blocking=False):
        raise HTTPException(429, "推理队列已满，请稍后再试。")
    submitted = False
    try:
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "影像文件过大，最多 48 MiB。")
            data.extend(chunk)
        if not data:
            raise HTTPException(400, "请选择非空影像文件。")
        job_id = jobs.submit(data, evaluate=evaluate, mode=mode)
        submitted = True
        return dict(id=job_id, state="queued")
    finally:
        if not submitted:
            jobs.slots.release()


def lookup(job_id):
    item = queue().get(job_id)
    if item is None:
        raise HTTPException(404, "任务不存在或已过期，请重新提交。")
    return item


@app.get("/inference/jobs/{job_id}")
def status(job_id: str):
    return lookup(job_id)[0]


def require_result(job_id):
    state, result = lookup(job_id)
    if result is None:
        raise HTTPException(409, state.get("message", "推理尚未完成。"))
    return result


@app.get("/inference/jobs/{job_id}/slices/{index}")
def slice_result(job_id: str, index: int):
    """同一层的四种显示灰度与二值掩码同时返回，防止翻层时串图。"""
    mask, z, display, _, extra = require_result(job_id)
    if not 0 <= index < len(z):
        raise HTTPException(404, "切片序号超出范围。")
    encoded = [base64.b64encode(x.tobytes()).decode("ascii") for x in display[index]]
    bits = base64.b64encode(np.packbits(mask[index]).tobytes()).decode("ascii")
    comparison = {}
    if "mask2d" in extra:
        comparison["mask2d"] = base64.b64encode(np.packbits(extra["mask2d"][index])).decode("ascii")
    if "labels" in extra:
        comparison["labels"] = base64.b64encode(extra["labels"][index].tobytes()).decode("ascii")
    return dict(**comparison, id=job_id, index=index, z=int(z[index]), size=mask.shape[-1],
                gray=encoded, mask=bits, foreground=int(mask[index].sum()))


@app.get("/inference/jobs/{job_id}/mask")
def full_result(job_id: str):
    """下载预处理网格上的完整掩码，保留 LPS 层号，不含输入影像与人工标注。"""
    mask, z, _, digest, extra = require_result(job_id)
    buf = io.BytesIO()
    np.savez_compressed(buf, mask=mask, z_index=z, threshold=queue().segmenter.info["threshold"],
                        input_sha256=np.frombuffer(digest, dtype=np.uint8), **extra)
    return Response(buf.getvalue(), media_type="application/octet-stream",
                    headers={"Content-Disposition": 'attachment; filename="prediction.npz"'})


surface_slot = BoundedSemaphore(1)


@app.post("/inference/surface/{case_id}/{scan_id}")
async def surface(case_id: str, scan_id: str, request: Request, variant: str = "primary"):
    """独立的后处理。短期队列过期或模型离线时也能从存档生成。"""
    import re
    if not all(re.fullmatch("[0-9a-f]{32}", key) for key in (case_id, scan_id)):
        raise HTTPException(400, "检查编号不合法")
    if variant not in ("primary", "2d", "difference"):
        raise HTTPException(400, "未知的三维视图")
    if not surface_slot.acquire(blocking=False):
        raise HTTPException(429, "重建服务正忙")
    try:
        packet = bytearray()
        async for chunk in request.stream():
            if len(packet) + len(chunk) > MAX_BYTES + 12 * 1024**2 + 4:
                raise HTTPException(413)
            packet.extend(chunk)
        if len(packet) < 5:
            raise HTTPException(400)
        length, = struct.unpack_from("<I", packet)
        if not 0 < length <= MAX_BYTES or not 0 < len(packet)-4-length <= 12 * 1024**2:
            raise HTTPException(400)
        from surface import generate
        glb = await run_in_threadpool(generate, packet[4:4+length], packet[4+length:], case_id, scan_id, variant)
        return Response(glb, media_type="model/gltf-binary")
    except HTTPException:
        raise
    except Exception as exc:
        logging.warning("Surface unavailable (%s)", type(exc).__name__)
        raise HTTPException(422, "3D 生成失败，请查看 2D 结果") from exc
    finally:
        surface_slot.release()
