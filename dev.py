"""开发环境启动器。python dev.py --check 会在验收结束后关闭本次启动的进程。"""

import argparse
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
MODEL = ROOT / "model-service"
JAR = BACKEND / "target/boot/brain-mri-backend-0.2.0.jar"
PYTHON = MODEL / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
HOST = "127.0.0.1"
HOME = f"http://{HOST}:5173/"
# 本机检查不经过系统代理，避免代理拦截 localhost。
HTTP = build_opener(ProxyHandler({}))


def prepare_java(force):
    """优先使用本机项目配置。其他机器可以直接使用 JAVA_HOME 和 PATH。"""
    config_file = ROOT / ".local/toolchain.json"
    config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
    home = config.get("java_home") or os.environ.get("JAVA_HOME")
    java = str(Path(home) / "bin/java") if home else "java"
    if os.name == "nt":
        java += ".exe"

    sources = [BACKEND / "pom.xml", *BACKEND.glob("src/main/**/*")]
    if force or not JAR.exists() or any(
        f.is_file() and f.stat().st_mtime > JAR.stat().st_mtime for f in sources
    ):
        mvn = config.get("maven", "mvn.cmd" if os.name == "nt" else "mvn")
        args = [mvn, "-B", "package"]
        if config.get("offline"):
            # 旧版演示只需构建运行包。离线机器可能尚未缓存 Surefire 的测试启动器。
            args.extend(["-o", "-Dmaven.test.skip=true"])
        env = os.environ.copy()
        if home:
            env["JAVA_HOME"] = home
        subprocess.run(args, cwd=BACKEND, env=env, check=True)
    return java


def check_ports(ports=(5173, 8080, 8000)):
    """端口冲突时先退出，避免误用或关闭别的项目。"""
    for port in ports:
        # Windows 的虚拟环境启动器退出后，子进程可能还需片刻才能释放端口。
        deadline = time.monotonic() + 2
        while True:
            try:
                with socket.socket() as sock:
                    sock.bind((HOST, port))
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"端口 {port} 无法使用，请检查是否已经启动。") from exc
                time.sleep(0.1)


def check_processes(processes):
    for name, process in processes.items():
        if process.poll() is not None:
            raise RuntimeError(f"{name} 已退出，请查看上方启动日志。")


def wait_ready(processes, url, service=None):
    """等待进程完成启动。校验响应内容，防止仅凭端口或 HTTP 200 误报成功。"""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        check_processes(processes)
        try:
            with HTTP.open(url, timeout=2) as response:
                body = response.read().decode("utf-8")
            if service:
                result = json.loads(body)
                ok = (
                    isinstance(result, dict)
                    and result.get("service") == service
                    and result.get("status") == "up"
                )
            else:
                ok = 'id="app"' in body and '/main.js' in body
            if ok:
                print(f"[OK] {url}", flush=True)
                return
        except (OSError, ValueError):
            pass  # 进程刚启动时可能还没有监听端口，稍后重试。
        time.sleep(0.4)
    raise RuntimeError(f"等待超时，请检查 {url} 和服务日志。")


def check_dicom():
    """验证新版 Java 入口、pydicom 解码和 Vite 转发，避免把旧版服务当成新版。"""
    with HTTP.open(HOME + "api/dicom/demo", timeout=70) as response:
        header_length = struct.unpack("<I", response.read(4))[0]
        if not 0 < header_length < 1_000_000:
            raise RuntimeError("DICOM 响应头异常。")
        index = json.loads(response.read(header_length))
        pixel_bytes = len(response.read())
    stacks = index.get("series", [])
    expected_order = list(range(1, 10))
    if (len(stacks) != 2 or pixel_bytes != 18 * 320 * 320 * 2
            or any([f["instance"] for f in s["slices"]] != expected_order for s in stacks)):
        raise RuntimeError("示例切片数量、顺序或像素长度不符。")
    print("[OK] DICOM: 2 series, 18 slices, 320 x 320", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="检查后自动退出")
    mode.add_argument("--open", action="store_true", help="检查通过后打开网页")
    mode.add_argument("--inference", action="store_true", help="打开四通道 AI 分割页")
    mode.add_argument("--check-inference", action="store_true", help="验证三端推理并自动退出")
    parser.add_argument("--build", action="store_true", help="强制重新打包 Java 后端")
    args = parser.parse_args()
    check_ports()
    if not PYTHON.exists() or not (FRONTEND / "node_modules/vite/bin/vite.js").exists():
        raise RuntimeError("缺少 Python 虚拟环境或前端依赖，请按 README 的首次安装说明操作。")
    java = prepare_java(args.build)
    processes = {}
    try:
        # 直接启动各运行时，以便退出时仅清理自己创建的进程。
        processes["Java"] = subprocess.Popen([java, "-jar", JAR], cwd=BACKEND)
        processes["Python"] = subprocess.Popen(
            [PYTHON, "-m", "uvicorn", "main:app", "--host", HOST, "--port", "8000"], cwd=MODEL
        )
        processes["Vue"] = subprocess.Popen(["node", "node_modules/vite/bin/vite.js"], cwd=FRONTEND)
        wait_ready(processes, f"http://{HOST}:8080/api/health", "backend")
        wait_ready(processes, f"http://{HOST}:8000/health", "model-service")
        wait_ready(processes, HOME)
        wait_ready(processes, HOME + "api/health", "backend")
        wait_ready(processes, HOME + "model/health", "model-service")
        if args.check or args.check_inference:
            check_dicom()
        if args.check_inference:
            subprocess.run([PYTHON, MODEL / "check_api.py"], cwd=ROOT, check=True)
            # 真实 HTTP 响应交给 Vue 组件，用内存画布逐像素核对。
            subprocess.run(["node", "--test", "viewer/component.test.cjs"], cwd=FRONTEND,
                           env={**os.environ, "MRI_LIVE_TEST": "1"}, check=True)
        print("检查通过，三个模块均可访问。", flush=True)
        if args.check or args.check_inference:
            return
        print(f"访问 {HOME}，按 Ctrl+C 结束。", flush=True)
        if args.open or args.inference:
            webbrowser.open(HOME + ("#inference" if args.inference else ""))
        while True:
            check_processes(processes)
            time.sleep(1)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止。")
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError, struct.error) as error:
        sys.exit(f"启动失败：{error}")
