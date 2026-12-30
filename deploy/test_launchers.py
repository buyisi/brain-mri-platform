"""启动入口回归。所有服务和模型均隔离，不访问常规病例库。"""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys

import pytest

import case_server


ROOT = Path(__file__).resolve().parents[1]


def test_stop_only_signals_same_project_and_port(tmp_path, monkeypatch):
    monkeypatch.setattr(case_server.dev, "ROOT", tmp_path)
    monkeypatch.setattr(case_server, "BACK_PORT", 12345)
    monkeypatch.setattr(case_server.dev, "prepare_java", lambda _: "java")
    monkeypatch.setattr(sys, "argv", ["case_server.py"])
    other = tmp_path / ".local/platform-23456.running"
    other.parent.mkdir()
    other.touch()
    active = other.with_name("platform-12345.running")
    events = []

    @contextmanager
    def services(java, folder, platform, dicom_only):
        events.append("start")
        try:
            yield {}
        finally:
            events.append("shutdown")

    def stop(_):
        assert active.exists()
        monkeypatch.setattr(sys, "argv", ["case_server.py", "--stop"])
        case_server.main()
        assert not active.exists()

    monkeypatch.setattr(case_server, "services", services)
    monkeypatch.setattr(case_server.dev, "check_processes", stop)
    case_server.main()
    case_server.main()  # 重复停止不应启动服务
    assert other.exists()
    assert events == ["start", "shutdown"]


@pytest.mark.skipif(os.name != "nt", reason="Windows batch entry points")
@pytest.mark.parametrize("script,report", [
    ("preprocess", "step3/qc/index.html"),
    ("train", "step4/index.html"),
    ("evaluate", "step5/index.html"),
])
def test_cached_report_opens_from_other_directory(tmp_path, script, report):
    root = tmp_path / "project with spaces"
    target = root / "outputs" / report
    target.parent.mkdir(parents=True)
    target.touch()
    batch = root / "scripts" / (script + ".cmd")
    batch.parent.mkdir()
    code = (ROOT / "scripts" / batch.name).read_text("ascii")
    # 用路径输出替代浏览器操作，测试进程看不到本机 Python 和权重。
    assert code.count('start ""') == 1
    batch.write_text(code.replace('start ""', "echo REPORT"), encoding="ascii")
    result = subprocess.run(
        [os.environ["COMSPEC"], "/d", "/c", str(batch)], cwd=tmp_path,
        env=dict(os.environ, PATH=""), stdin=subprocess.DEVNULL, capture_output=True, timeout=8,
    )
    assert result.returncode == 0, result.stderr
    assert b'REPORT "' in result.stdout
    assert result.stdout.strip().replace(b"/", b"\\").endswith(
        b"\\outputs\\" + report.replace("/", "\\").encode("ascii") + b'"'
    )
