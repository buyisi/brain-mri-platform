"""只读回放已保存的 GLI 输入，核对各模型 FastAPI 输出与离线评价的坐标和掩码。"""
import argparse
import io
import os
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import numpy as np

from training.expanded import OUT, read, sha, write_json
from .expanded import baseline, verify


def check(payload_file, name, out=OUT):
    verify(out)
    report = read(out / "comparison.json")
    if report["locked"] != read(out / "locked.json"):
        raise ValueError("评估与候选权重不匹配")
    row = next(r for r in report["results"] if r["case"] == name and r["split"] == "audit")
    payload = payload_file.read_bytes()
    sys.path.insert(0, str(Path("model-service").resolve()))
    from main import app
    results = {}
    with np.load(out / (name+".npz")) as expected, np.load(io.BytesIO(payload)) as inputs:
        if (not np.array_equal(inputs["z_index"], expected["z"])
                or not np.array_equal(inputs["mask"], expected["reference"])):
            raise ValueError("输入检查与复核病例不匹配")
        models = {"base": baseline(out), "candidate": out / "best.pt"}
        if "control" in report["locked"]:
            models["control"] = out / "control/best.pt"
        extra = out / "guarded"
        if report.get("experiment") == "hard-negative" and (extra / "comparison.json").exists():
            import torch
            from training.finetune import predict
            from .expanded import load
            from .guarded import measure
            lock = read(extra / "locked.json")
            if (lock != read(extra / "comparison.json")["locked"]
                    or sha(extra / "best.pt") != lock["best_sha256"]
                    or sha(out / "locked.json") != lock["parent_lock"]):
                raise ValueError("补充实验权重不符")
            models["guarded"] = extra / "best.pt"
            device = torch.device("cuda")
            guarded = predict(load(models["guarded"],device), inputs["images"], device)
            row["guarded"] = measure(expected["reference"],guarded)
        for kind, weights in models.items():
            os.environ["MRI_WEIGHTS"] = str(weights.resolve())
            with TestClient(app) as client:
                info = client.get("/inference/info").raise_for_status().json()
                task = client.post("/inference/jobs?evaluate=true", content=payload,
                                   headers={"Content-Type": "application/octet-stream"})
                url = "/inference/jobs/" + task.raise_for_status().json()["id"]
                deadline = time.monotonic() + 120
                while True:
                    status = client.get(url).raise_for_status().json()
                    if status["state"] == "succeeded":
                        break
                    if status["state"] == "failed" or time.monotonic() > deadline:
                        raise RuntimeError(status)
                    time.sleep(.15)
                ref = status["reference"]
                data = client.get(url+"/mask").raise_for_status().content
                with np.load(io.BytesIO(data)) as mask:
                    if (info["threshold"] != .5 or float(mask["threshold"]) != .5
                            or ref["dice"] != row[kind]["dice"]
                            or not np.array_equal(mask["mask"], guarded if kind=="guarded" else expected[kind])
                            or not np.array_equal(mask["z_index"], expected["z"])):
                        raise ValueError("接口和离线结果不一致")
                results[kind] = dict(model=info["model"], epoch=info["epoch"],
                                     threshold=info["threshold"], foreground=status["foreground"], **ref)
                print(kind, results[kind], flush=True)
    write_json(out / "service-check.json", dict(case=name, verified=True, **results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("name")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    check(args.input, args.name, args.out)
