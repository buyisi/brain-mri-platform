"""解析网页当前使用的权重。实验产物只有显式启用后才影响网页。"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE = "web-model.json"


def resolve_weights(root=ROOT, override=None):
    if override:
        return Path(override)
    outputs = (root / "outputs").resolve()
    manifest = outputs / ACTIVE
    if not manifest.exists():
        return outputs / "step4/best.pt"
    entry = json.loads(manifest.read_text(encoding="utf-8"))
    path = (outputs / entry["path"]).resolve()
    if (not path.is_relative_to(outputs) or path.suffix != ".pt" or entry["threshold"] != .50
            or sha256(path.read_bytes()).hexdigest() != entry["sha256"]):
        raise ValueError("已启用的模型文件或阈值与选模记录不符")
    return path
