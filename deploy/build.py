"""将镜像下载与项目构建分开，方便排查网络问题和重复使用本地缓存。"""

from pathlib import Path
import re
import subprocess
import time


def base_images(root):
    # 从实际 FROM 声明中取镜像，忽略多阶段构建的本地名称。
    images = ["mysql:8.4"]
    for folder in ("model-service", "backend", "frontend"):
        stages = set()
        for line in (root/folder/"Dockerfile").read_text(encoding="utf8").splitlines():
            parts = line.strip().split()
            if not parts or parts[0].upper() != "FROM":
                continue
            name = parts[1]
            if name not in stages and name not in images:
                images.append(name)
            if len(parts) == 4 and parts[2].upper() == "AS":
                stages.add(parts[3])
    return images


def execute(command, root, env, log, *, check=True):
    """保留首个错误和完整进度，避免控制台刷新时只留下最后一个失败步骤。"""
    with Path(log).open("a", encoding="utf8") as out:
        with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf8", errors="replace") as process:
            for line in process.stdout:
                for key in ("MRI_DB_PASSWORD","MRI_ROOT_PASSWORD"):
                    if env.get(key):
                        line = line.replace(env[key],"[redacted]")
                line = re.sub(r"(https?://)[^/\s]+@",r"\1[redacted]@",line)
                line = re.sub(r"(https?://\S+?)\?\S+",r"\1?[redacted]",line)
                out.write(line)
                out.flush()
                print(line,end="",flush=True)
            code = process.wait()
    if code and check:
        raise subprocess.CalledProcessError(code,command)
    return code


def fetch_images(cli, root, env, log):
    for name in base_images(root):
        found = subprocess.run([cli,"image","inspect",name], env=env, cwd=root,
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
        if found.returncode == 0:
            print("[OK] 本机已有",name, flush=True)
            continue
        for attempt in range(1,4):
            print(f"拉取 {name}，第 {attempt}/3 次", flush=True)
            if execute([cli,"pull",name],root,env,log,check=False) == 0:
                break
            if attempt != 3:
                time.sleep(4*attempt)
        else:
            raise RuntimeError(f"无法下载 {name}。已下载的镜像会保留，请检查 Docker Desktop 网络后重新运行。")
