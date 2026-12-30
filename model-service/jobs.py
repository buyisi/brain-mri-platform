"""短期内存任务。单个推理线程独占模型，HTTP 线程可随时查询进度。"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import logging
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import uuid4

import numpy as np
import torch

from inference import InputError, reference_metrics

TTL = 15 * 60
KEEP = 3


class Jobs:
    def __init__(self, segmenter, context=None, multiclass=None):
        self.context = context
        self.modes = ["2d", "25d", "compare"] if context else ["2d"]
        self.multiclass = multiclass
        if multiclass is not None:
            self.modes.append('multiclass')
        self.segmenter = segmenter
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="unet")
        # 在读取大文件前占用名额，同时最多接受两个正在上传、排队或计算的任务。
        self.slots = BoundedSemaphore(2)
        self.lock = Lock()
        self.items = {}

    def submit(self, payload, evaluate=False, mode="2d"):
        job_id = uuid4().hex
        with self.lock:
            self.items[job_id] = dict(status=dict(id=job_id, state="queued", completed=0, total=0))
        self.pool.submit(self._process, job_id, payload, evaluate, mode)
        return job_id

    def _process(self, job_id, payload, evaluate, mode):
        start = monotonic()

        def progress(done, total):
            with self.lock:
                self.items[job_id]["status"].update(state="running", completed=done, total=total)

        try:
            engine = {"2d": self.segmenter, "25d": self.context, "compare": self.context,
                      "multiclass": self.multiclass}[mode]
            extra = {}
            if mode == "compare":
                # 进度和存档中的 total 始终是切片数，两个模型各占一半进度。
                mask, z, display = engine.run(payload, lambda d, n: progress(d // 2, n))
                other, other_z, _ = self.segmenter.run(payload, lambda d, n: progress((n + d) // 2, n))
                if not np.array_equal(z, other_z) or mask.shape != other.shape:
                    raise InputError("两次分割的切片网格不一致。")
                extra["mask2d"] = other
            else:
                mask, z, display = engine.run(payload, progress)
            if mode == "multiclass":
                # 保留原始类别，掩码、体积和参考对照均按 WT 计算，不累加类别编号。
                extra["labels"] = mask
                mask = (mask != 0).astype(np.uint8)
            counts = mask.sum(axis=(1, 2))
            peak = int(counts.argmax()) if counts.any() else len(z) // 2
            info = engine.info
            update = dict(state="succeeded", mode=mode, peak=peak, foreground=int(counts.sum()),
                          peak_z=int(z[peak]), peak_pixels=int(counts[peak]),
                          positive_slices=int(np.count_nonzero(counts)),
                          model=info.get("model"), epoch=info.get("epoch"),
                          threshold=info["threshold"], seconds=round(monotonic() - start, 3))
            if evaluate:
                # 第 7 步可选复核。先完成推理，再比较同一文件的标签，不改变任何预测。
                update["reference"] = reference_metrics(payload, mask)
            if mode == "compare":
                update["comparison_model"] = self.segmenter.info["model"]
                if evaluate:
                    ref = reference_metrics(payload, other)
                    update["comparison_reference"] = ref
                    if ref["state"] == "scored":
                        extra["scores2d"] = np.array([ref["dice"], ref["iou"]], dtype=np.float64)
            if mode == "multiclass":
                from mri_arrays import region_summary
                update["multiclass"], _ = region_summary(payload if evaluate else None, extra["labels"])
            result = (mask, z, display, sha256(payload).digest(), extra)
        except InputError as exc:
            update, result = dict(state="failed", message=str(exc)), None
        except torch.cuda.OutOfMemoryError:
            update, result = dict(state="failed", message="显存不足，请释放显存或改用 CPU。"), None
        except Exception:
            logging.exception("Inference failed")
            update, result = dict(state="failed", message="推理失败，请检查模型服务日志。"), None
        with self.lock:
            item = self.items[job_id]
            item["status"].update(update)
            item.update(result=result, finished=monotonic())
            self._prune()
        self.slots.release()

    def _prune(self):
        # 终态结果保存 15 分钟，最多保留最近 3 份。不清除正在运行的任务。
        finished = sorted((item["finished"], key) for key, item in self.items.items()
                          if "finished" in item)
        for i, (timestamp, key) in enumerate(finished):
            if monotonic() - timestamp >= TTL or i < len(finished) - KEEP:
                del self.items[key]

    def expire(self):
        with self.lock:
            self._prune()

    def get(self, job_id):
        with self.lock:
            self._prune()
            if job_id not in self.items:
                return None
            item = self.items[job_id]
            return item["status"].copy(), item.get("result")
