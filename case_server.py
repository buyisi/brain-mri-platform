"""本机病例管理启动器。--check 在临时实例上完成真实推理及重启验收。"""

from contextlib import contextmanager
import argparse
import os
import subprocess
import sys
import tempfile
import time
import webbrowser

import dev
import local_mysql
from local_mysql import database

MODEL_PORT = int(os.environ.get("MRI_MODEL_PORT","8000"))
BACK_PORT = int(os.environ.get("MRI_BACK_PORT","8080"))
WEB_PORT = int(os.environ.get("MRI_WEB_PORT","5173"))
HOME = f"http://{dev.HOST}:{BACK_PORT}/"
dev.HOME = f"http://{dev.HOST}:{WEB_PORT}/"
local_mysql.PORT = int(os.environ.get("MRI_MYSQL_PORT","13307"))
PAGE = HOME + "step7.html"


@contextmanager
def services(java, folder, platform=False, dicom_only=False):
    dev.check_ports((BACK_PORT, WEB_PORT) if dicom_only else (BACK_PORT, MODEL_PORT, WEB_PORT) if platform else (BACK_PORT, MODEL_PORT))
    with database(folder) as config:
        config["SERVER_PORT"] = str(BACK_PORT)
        config["MRI_MODEL_URL"] = os.environ.get("MRI_MODEL_URL", f"http://{dev.HOST}:{MODEL_PORT}")
        if dicom_only:
            config["MRI_WORKER"] = "false"
        processes = {}
        try:
            # 仅向 Java 子进程提供本项目的应用账号，FastAPI 不持有数据库口令。
            processes["Java"] = subprocess.Popen([java, "-jar", dev.JAR], cwd=dev.BACKEND,
                                                 env={**os.environ, **config})
            if not dicom_only:
                processes["Python"] = subprocess.Popen(
                    [dev.PYTHON, "-m", "uvicorn", "main:app", "--host", dev.HOST, "--port", str(MODEL_PORT)],
                    cwd=dev.MODEL)
            dev.wait_ready(processes, HOME + "api/health", "backend")
            if not dicom_only:
                dev.wait_ready(processes, f"http://{dev.HOST}:{MODEL_PORT}/health", "model-service")
            with dev.HTTP.open(HOME + "api/cases", timeout=10) as reply:
                if not reply.read().startswith(b"["):
                    raise RuntimeError("未收到病例列表，请检查 Spring cases 配置。")
            print("[OK] Spring Boot + MySQL" + (" · 仅阅片" if dicom_only else " + FastAPI"), flush=True)
            if platform:
                processes["Vue"] = subprocess.Popen(
                    ["node", "node_modules/vite/bin/vite.js"], cwd=dev.FRONTEND,
                    env={**os.environ, "VITE_CASES": "true",
                         "VITE_DICOM_PORTAL": "true" if dicom_only else os.environ.get("VITE_DICOM_PORTAL", "false")})
                dev.wait_ready(processes, dev.HOME)
                dev.wait_ready(processes, dev.HOME + "api/health", "backend")
                if not dicom_only:
                    dev.wait_ready(processes, dev.HOME + "model/health", "model-service")
                with dev.HTTP.open(dev.HOME + "api/cases", timeout=10) as reply:
                    if not reply.read().startswith(b"["):
                        raise RuntimeError("Vue 无法读取病例。")
            yield processes
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
            for process in processes.values():
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def request_stop(marker):
    """仅通知当前项目、当前后端端口的本机启动器退出。"""
    try:
        marker.unlink()
    except FileNotFoundError:
        print("未检测到已就绪的本机平台。")
    else:
        print("已发送停止请求，请等待原启动窗口完成服务和数据库清理。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="在独立临时数据库验证两次启动")
    parser.add_argument("--open", action="store_true", help="打开本机接口验收页")
    parser.add_argument("--platform", action="store_true", help="启动 Vue 综合阅片平台")
    parser.add_argument("--dicom-only", action="store_true", help="仅启动病例和 MRI 阅片，不加载模型")
    parser.add_argument("--stop", action="store_true", help="停止已就绪的本机平台，保留病例库")
    args = parser.parse_args()
    local = dev.ROOT / ".local"
    marker = local / f"platform-{BACK_PORT}.running"
    if args.stop:
        if args.check or args.open or args.dicom_only or args.platform:
            parser.error("--stop 需单独使用")
        request_stop(marker)
        return
    if args.dicom_only:
        args.platform = True
    if args.platform and not (dev.FRONTEND / "node_modules/vite/bin/vite.js").exists():
        sys.exit("请先安装前端依赖，运行 npm.cmd --prefix frontend ci。")
    java = dev.prepare_java(False)
    local.mkdir(exist_ok=True)
    if args.check and args.dicom_only:
        with tempfile.TemporaryDirectory(prefix="step11-test-", dir=local) as test:
            folder = dev.ROOT.joinpath(test).resolve()
            assert folder.parent == local.resolve() and folder.name.startswith("step11-test-")
            for phase in ("write", "restart"):
                with services(java, folder, True, True):
                    subprocess.run([dev.PYTHON, dev.ROOT / "check_dicom.py", phase, folder], check=True, cwd=dev.ROOT)
        return
    if args.check:
        # Python 仅清理这次调用专门创建的测试目录，不触碰实际病例目录。
        with tempfile.TemporaryDirectory(prefix="step7-test-", dir=local) as test:
            folder = dev.ROOT.joinpath(test).resolve()
            assert folder.parent == local.resolve() and folder.name.startswith("step7-test-")
            for phase in ("write", "restart"):
                with services(java, folder, args.platform):
                    subprocess.run([dev.PYTHON, dev.ROOT / "check_cases.py", phase, folder / "verify.json"],
                                   cwd=dev.ROOT, check=True)
                    if args.platform and phase == "restart":
                        # 读取 Vite 实际编译的入口，防止错误启动到单独的 DICOM 模式。
                        with dev.HTTP.open(dev.HOME + "App.vue", timeout=15) as reply:
                            source = reply.read().decode("utf8")
                        if "VITE_CASES" not in source or "platform/Platform.vue" not in source:
                            raise RuntimeError("未载入 Vue 病例平台入口。")
                        dev.check_dicom()
                        subprocess.run(["node", "--test", "platform/workflow.test.cjs"], cwd=dev.FRONTEND,
                                       env={**os.environ, "MRI_PLATFORM_TEST": "1"}, check=True)
        return
    with services(java, local / "step7", args.platform, args.dicom_only) as processes:
        page = dev.HOME + "#cases" if args.platform else PAGE
        # 通过端口和健康检查后才登记。停止操作由本启动器执行，保留正常的资源清理顺序。
        marker.touch()
        try:
            print(f"访问 {page}，运行 stop.cmd 或按 Ctrl+C 停止本项目服务。", flush=True)
            if args.open:
                webbrowser.open(page)
            while marker.exists():
                dev.check_processes(processes)
                time.sleep(0.5)
        finally:
            marker.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("服务已停止。")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f"启动或检查失败，请查看上方日志。{err}")
