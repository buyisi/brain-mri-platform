"""第 9 步。只依赖 Python 3.10+ 标准库及 Docker Compose，默认仅暴露本机网页。"""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import webbrowser

from deploy.build import execute, fetch_images
from deploy.verify import exercise, ready, require
from training.web_weights import resolve_weights

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".local" / "step9"
PROJECT = "brain-mri-platform"


def inputs():
    weights = resolve_weights(ROOT)
    require(weights.is_file() and weights.stat().st_size > 0, "请检查网页选定的模型权重。")
    samples = sorted(p for p in (ROOT/"outputs/step3/test").glob("case-*.npz")
                     if re.fullmatch(r"case-\d+\.npz", p.name) and p.is_file() and not p.is_symlink())
    require(samples and 0 < samples[0].stat().st_size <= 48*1024**2,
            "请准备第 3 步的 outputs/step3/test/case-数字.npz，最大 48 MiB。")
    return samples[0]


def docker_cli():
    cli = shutil.which("docker")
    if not cli and os.name == "nt":
        for folder in (Path.home()/"AppData/Local/Programs/DockerDesktop",
                       Path(os.environ["ProgramFiles"])/"Docker/Docker"):
            path = folder/"resources/bin/docker.exe"
            if path.is_file():
                cli = str(path)
                break
    require(cli, "未找到 Docker，请安装 Docker Desktop 或 Docker Engine 和 Compose 插件。")
    subprocess.run([cli,"compose","version"], check=True, timeout=20)
    return cli


def credentials():
    # 不在命令行、源码或镜像里保存真实密码。常规停止只移除容器，保留两份数据卷。
    file = STATE/"database.env"
    if not file.exists():
        STATE.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            out.write("MRI_DB_PASSWORD="+secrets.token_hex(28)+"\n")
            out.write("MRI_ROOT_PASSWORD="+secrets.token_hex(28)+"\n")
    pairs = dict(line.split("=",1) for line in file.read_text(encoding="ascii").splitlines())
    require(set(pairs)=={"MRI_DB_PASSWORD","MRI_ROOT_PASSWORD"}
            and all(re.fullmatch("[a-f0-9]{56}",p) for p in pairs.values()),
            "本地凭据文件异常，请从备份恢复 .local/step9/database.env。")
    return pairs


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


def run(args):
    cli = docker_cli()
    if not args.config:
        status = subprocess.run([cli,"info","--format","{{.OSType}}"], capture_output=True,
                                text=True, errors="replace", timeout=35)
        if status.returncode:
            print(status.stderr.strip(), file=sys.stderr)
            raise RuntimeError("无法连接 Docker 引擎。请在 Docker Desktop 显示运行中后，用能正常运行 docker info 的终端启动。")
        require(status.stdout.strip()=="linux","本项目需要 Linux 容器。")
    transient = args.check or args.config
    sample = inputs() if not args.stop else None
    project = "brainmri-check-"+secrets.token_hex(10) if transient else PROJECT
    port = free_port() if args.check else args.port
    home = "http://127.0.0.1:"+str(port)
    # 自检凭据仅在本次进程中使用，使用随机项目名隔离测试库和文件卷。
    env = os.environ.copy()
    if transient or args.stop:
        env.update(MRI_DB_PASSWORD=secrets.token_hex(28), MRI_ROOT_PASSWORD=secrets.token_hex(28))
    else:
        if not (STATE/"database.env").exists():
            previous = subprocess.check_output([cli,"volume","ls","-q",
                        "--filter","label=com.docker.compose.project="+project],timeout=30)
            require(not previous.strip(), "检测到已有数据卷，请先恢复配套 .local/step9/database.env。")
        env.update(credentials())
    env["MRI_HTTP_PORT"] = str(port)
    if sample:
        env["MRI_SAMPLE"] = "./"+sample.relative_to(ROOT).as_posix()
        env["MRI_WEB_WEIGHTS"] = "./"+resolve_weights(ROOT).relative_to(ROOT).as_posix()

    STATE.mkdir(parents=True,exist_ok=True)
    log = STATE / ("last-check.log" if args.check else "last-config.log" if args.config else "last-run.log")
    log.write_text("",encoding="utf8")
    print("本次日志",log,flush=True)
    files = ["-f", "docker-compose.yml"]
    expected_modes = ["2d"]
    context = ROOT / "outputs/context-v1"
    if all((context/name).is_file() and not (context/name).is_symlink()
           for name in ("best.pt", "locked.json", "comparison.json")):
        files.extend(["-f", "docker-compose.context.yml"])
        expected_modes.extend(["25d", "compare"])
    multi = ROOT / "outputs/multiclass-v1"
    if all((multi/name).is_file() and not (multi/name).is_symlink()
           for name in ("best.pt", "locked.json", "comparison.json")):
        files.extend(["-f", "docker-compose.multiclass.yml"])
        expected_modes.append("multiclass")

    def compose(*options, check=True):
        return execute([cli,"compose","--progress","plain","-p",project,*files,*options],
                       ROOT,env,log,check=check)

    compose("config","--quiet")
    if args.config:
        print("按本地文件配置的模式（未加载权重）", ", ".join(expected_modes))
        print("[OK] Compose 配置和本地输入文件通过检查。此命令不连接 Docker 引擎。")
        return
    if args.stop:
        compose("down")
        print("容器已停止，病例和影像数据卷已保留。")
        return

    def up(build):
        if build:
            fetch_images(cli,ROOT,env,log)
            # 避免四个服务同时争用宽带。每次构建沿用本机已有的层。
            for service in ("frontend","backend","model"):
                compose("build",service)
        compose("up","-d","--no-build","--pull","never","--wait","--wait-timeout","300")

    if args.check:
        @contextmanager
        def isolated(build):
            up(build)
            yield home
            compose("down")

        result_path = STATE/"last-check.json"
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        result_path.write_text(json.dumps({"started":stamp,"status":"running"}),encoding="utf8")
        print("独立验收项目", project, flush=True)
        try:
            result = exercise(isolated, sample, expected_modes)
            result_path.write_text(json.dumps({"started":stamp,"status":"passed",**result},indent=2),encoding="utf8")
        except BaseException as exc:
            with log.open("a",encoding="utf8") as stream:
                print("验收失败",exc,file=stream)
            result_path.write_text(json.dumps({"started":stamp,"status":"failed"}),encoding="utf8")
            compose("ps","-a",check=False)
            compose("logs","--tail","30",check=False)
            raise
        finally:
            # 只清理本次随机测试项目，绝不对常规项目执行 down -v。
            if re.fullmatch(r"brainmri-check-[a-f0-9]{20}",project):
                compose("down","--volumes","--rmi","local")
        print("[OK] Docker 全流程验收通过。")
    else:
        up(True)
        ready(home, expected_modes)
        print("打开",home+"/#cases","，停止服务请运行 python deploy.py --stop。")
        if args.open:
            webbrowser.open(home+"/#cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check",action="store_true",help="空库上传并重新部署验证，使用独立临时卷")
    modes.add_argument("--config",action="store_true",help="只检查输入与 Compose 配置")
    modes.add_argument("--stop",action="store_true",help="停止常规项目，保留数据卷")
    modes.add_argument("--open",action="store_true",help="启动并打开浏览器")
    parser.add_argument("--port",type=int,default=8090,help="常规部署本机端口，默认 8090")
    options = parser.parse_args()
    if not 1 <= options.port <= 65535:
        parser.error("端口范围为 1 至 65535")
    try:
        run(options)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
        sys.exit(f"部署或验收未完成。{err}")
