"""本机生产构建回归。与 Docker 使用同一套 HTTP 验收，服务由本机工具链启动。"""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import tempfile

import case_server
import dev
from .verify import exercise


def main():
    dev.check_ports((5173,8080,8000))
    sample = next(iter(sorted((dev.ROOT/"outputs/step3/test").glob("case-*.npz"))), None)
    if not sample:
        raise RuntimeError("缺少第 3 步测试样例。")
    # 模拟 CPU 部署，指定服务地址，使用临时的 MySQL 和上传目录。
    os.environ.update(MRI_DEVICE="cpu", MRI_MODEL_URL="http://127.0.0.1:8000", MRI_DB_HOST="127.0.0.1")
    java = dev.prepare_java(True)
    local = dev.ROOT/".local"
    local.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local, prefix="step9-test-") as tmp:
        root = Path(tmp).resolve()
        if root.parent != local.resolve() or not root.name.startswith("step9-test-"):
            raise RuntimeError("临时目录异常")
        dist = root/"web"
        vite = ["node","node_modules/vite/bin/vite.js"]
        subprocess.run([*vite,"build","--outDir",str(dist)],cwd=dev.FRONTEND,check=True,
                       env={**os.environ,"VITE_CASES":"true"})

        @contextmanager
        def start(first):
            print("首次部署" if first else "服务全部停止后重新部署",flush=True)
            with case_server.services(java,root/"store") as processes:
                # 沿用本项目的代理，实际提供构建后的静态文件，不使用开发服务器。
                processes["Vue preview"] = subprocess.Popen(
                    [*vite,"preview","--outDir",str(dist),"--port","5173","--host",dev.HOST,"--strictPort"],
                    cwd=dev.FRONTEND)
                dev.wait_ready(processes,dev.HOME+"api/health","backend")
                dev.wait_ready(processes,dev.HOME+"model/health","model-service")
                yield dev.HOME.rstrip("/")

        exercise(start, sample)
    print("[OK] 本机 CPU 重新部署验证通过。Docker 容器需另行验收。")


if __name__ == "__main__":
    main()
