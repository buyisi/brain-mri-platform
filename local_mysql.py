"""第 7 步的独立 MySQL 8 开发实例。只使用项目自己的目录，不调用系统服务。"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 13307


def key():
    return "Bm7_" + secrets.token_hex(24)


def configured_user(folder):
    """只在首次运行创建本项目的随机口令。已有数据而口令丢失时不重置。"""
    auth = folder / "access.json"
    if not auth.exists():
        if (folder / "db").exists():
            raise RuntimeError("项目数据库已有数据，但缺少 access.json。请恢复配套配置。")
        with auth.open("x", encoding="ascii") as file:
            json.dump(dict(app=key(), stop=key()), file)
        auth.chmod(0o600)
    account = json.loads(auth.read_text(encoding="ascii"))
    if not all(re.fullmatch(r"Bm7_[a-f0-9]{48}", account[k]) for k in ("app", "stop")):
        raise RuntimeError("本机项目数据库配置不完整。")
    return account


def client_call(bin_dir, folder, user, command):
    # 密码只在本机的受忽略目录中使用，不经控制台或进程参数传递。
    return subprocess.run([bin_dir / command[0], f"--defaults-file={folder / (user + '.cnf')}",
                           "--protocol=TCP", "--host=" + HOST, "--port=" + str(PORT),
                           "--connect-timeout=2", *command[1:]], capture_output=True, timeout=25)


@contextmanager
def database(folder):
    """只管理本启动器创建的进程。明确指定独立目录、端口和配置，不读取系统 my.ini。"""
    server = shutil.which("mysqld")
    if not server:
        raise RuntimeError("未找到 mysqld，请将 MySQL 8 的 bin 目录加入 PATH。")
    bin_dir = Path(server).parent
    with socket.socket() as sock:
        try:
            sock.bind((HOST, PORT))
        except OSError as exc:
            raise RuntimeError(f"项目 MySQL 端口 {PORT} 已被占用，未连接或停止其他实例。") from exc
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    auth = configured_user(folder)
    db = folder / "db"
    init = folder / "bootstrap.sql"
    log = folder / "mysql.log"
    marker = folder / "initialized"
    args = [server, "--no-defaults", f"--basedir={bin_dir.parent}", f"--datadir={db}",
            "--mysqlx=OFF", "--skip-log-bin", "--secure-file-priv=NULL", "--local-infile=OFF",
            "--innodb-buffer-pool-size=64M", "--innodb-log-file-size=16M",
            "--max-connections=25", "--console"]
    creation = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    with log.open("ab") as output:
        if not (db / "auto.cnf").exists():
            print("正在初始化项目专用 MySQL 数据目录…", flush=True)
            setup = subprocess.run([*args, "--initialize"], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, **creation)
            for line in setup.stdout.splitlines():
                if b"password" not in line.lower():
                    output.write(line + b"\n")
            output.flush()
            if setup.returncode:
                raise RuntimeError(f"项目数据库初始化失败，请检查 {log}。")
        # MySQL 自行生成随机初始管理员密码。独立账号仅具有业务表所需权限或停机权限。
        if not marker.exists():
            init.write_text(
                "CREATE DATABASE IF NOT EXISTS brainmri CHARACTER SET utf8mb4;\n"
                f"CREATE USER IF NOT EXISTS 'brainapp'@'127.0.0.1' IDENTIFIED BY '{auth['app']}';\n"
                "GRANT SELECT,INSERT,UPDATE,CREATE,REFERENCES,INDEX ON brainmri.* TO 'brainapp'@'127.0.0.1';\n"
                f"CREATE USER IF NOT EXISTS 'brainstop'@'127.0.0.1' IDENTIFIED BY '{auth['stop']}';\n"
                "GRANT SHUTDOWN ON *.* TO 'brainstop'@'127.0.0.1';\n", encoding="ascii")
            init.chmod(0o600)
            args.append(f"--init-file={init.as_posix()}")
        for user in ("app", "stop"):
            cfg = folder / (user + ".cnf")
            cfg.write_text(f"[client]\nuser=brain{user}\npassword={auth[user]}\n", encoding="ascii")
            cfg.chmod(0o600)
        proc = subprocess.Popen([*args, f"--bind-address={HOST}", f"--port={PORT}",
                                 f"--pid-file={folder / 'instance.pid'}"],
                                stdout=output, stderr=output, **creation)
        ready = False
        try:
            deadline = time.monotonic() + 75
            while proc.poll() is None and time.monotonic() < deadline:
                result = client_call(bin_dir, folder, "app", ["mysql", "-N", "-B", "brainmri",
                                                             "-e", "SELECT @@datadir"])
                if not result.returncode:
                    actual = Path(os.fsdecode(result.stdout.strip())).resolve()
                    if actual != db.resolve():
                        raise RuntimeError("数据库目录与当前项目不符，拒绝连接。")
                    ready = True
                    break
                time.sleep(.4)
            if not ready:
                raise RuntimeError(f"项目 MySQL 未能就绪，请检查 {log}。")
            marker.touch()
            init.unlink(missing_ok=True)
            print(f"[OK] MySQL 8 / {HOST}:{PORT} / brainmri", flush=True)
            yield dict(SPRING_PROFILES_ACTIVE="cases", MRI_DB_PASSWORD=auth["app"],
                       MRI_DB_PORT=str(PORT), MRI_STORAGE=str(folder / "files"))
        finally:
            if proc.poll() is None:
                try:
                    if ready:
                        client_call(bin_dir, folder, "stop", ["mysqladmin", "shutdown"])
                    if not ready:
                        proc.terminate()
                    proc.wait(timeout=25)
                except (OSError, subprocess.TimeoutExpired):
                    proc.terminate()
                    proc.wait(timeout=10)
            for name in ("app.cnf", "stop.cnf", "bootstrap.sql"):
                (folder / name).unlink(missing_ok=True)
