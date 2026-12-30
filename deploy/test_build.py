"""部署工具测试。使用临时目录，不创建或删除任何真实容器。"""

import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from deploy import build
from deploy import verify


def test_only_external_images_are_pulled():
    images = build.base_images(Path(__file__).resolve().parents[1])
    assert images[0] == "mysql:8.4"
    assert len(images) == len(set(images)) == 5
    assert {n.split(":")[0] for n in images} == {"mysql","nginx","python","maven","node"}


def test_cached_images_and_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(build, "base_images", lambda _: ["local","missing"])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd,int(cmd[-1]!="local")))
    calls = []
    def pull(cmd, *args, **kw):
        calls.append(cmd)
        return int(len(calls)<2)
    monkeypatch.setattr(build, "execute", pull)
    monkeypatch.setattr(build.time, "sleep", lambda delay: None)
    build.fetch_images("docker",tmp_path,{},tmp_path/"check.log")
    assert calls == [["docker","pull","missing"]]*2


def test_download_failure_stops_before_build(monkeypatch, tmp_path):
    monkeypatch.setattr(build, "base_images", lambda _: ["missing"])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd,1))
    calls = []
    monkeypatch.setattr(build, "execute", lambda *a, **kw: calls.append(1) or 1)
    monkeypatch.setattr(build.time, "sleep", lambda delay: None)
    with pytest.raises(RuntimeError,match="missing"):
        build.fetch_images("docker",tmp_path,{},tmp_path/"check.log")
    assert len(calls)==3


def test_log_omits_env_password_and_url_tokens(tmp_path):
    log = tmp_path/"build.log"
    command = [sys.executable,"-c","print('db-token https://key@registry.test/image?token=temporary')"]
    build.execute(command,tmp_path,dict(os.environ,MRI_DB_PASSWORD="db-token"),log)
    message = log.read_text(encoding="utf8")
    assert "registry.test" in message
    assert all(token not in message for token in ("db-token","key@","temporary"))


def test_check_requires_empty_database(monkeypatch):
    monkeypatch.setattr(verify,"ready",lambda home, expected_modes: None)
    seen = []
    def existing(home, path, *args, **kwargs):
        seen.append(path)
        return [{"id":"existing"}]
    monkeypatch.setattr(verify,"request",existing)
    with pytest.raises(RuntimeError, match="空库"):
        verify.upload("http://127.0.0.1",None)
    assert seen == ["/api/cases"]


def test_model_training_sources_are_in_build_context():
    root = Path(__file__).resolve().parents[1]
    # training/* 默认排除，网络、数据处理和权重校验源码需逐项放行。
    rules = (root / ".dockerignore").read_text(encoding="utf8").splitlines()
    exclusions = rules.index("training/*")
    dockerfile = (root / "model-service/Dockerfile").read_text(encoding="utf8")
    sources = {src for line in dockerfile.splitlines() if line.startswith("COPY ")
               for src in shlex.split(line)[1:-1] if src.startswith("training/")}
    assert "training/multiclass.py" in sources
    for src in sources:
        assert (root / src).is_file(), src
        assert "!" + src in rules[exclusions + 1:], src


def test_ready_checks_requested_models(monkeypatch):
    info = dict(channels=["t1", "t1ce", "t2", "flair"], size=224,
                model="UNet", device="cpu", modes=["2d"])
    replies = {"/": b'<div id="app"></div><script src="/assets/app.js"></script>',
               "/api/health": {"service": "backend"}, "/model/health": {"model_ready": True},
               "/api/inference/info": info}
    monkeypatch.setattr(verify, "request", lambda home, path, **kw: replies[path])
    verify.ready("local")
    required = ["2d", "25d", "compare", "multiclass"]
    with pytest.raises(RuntimeError, match="25d, compare, multiclass"):
        verify.ready("local", required)
    info["modes"] = required.copy()
    verify.ready("local", required)
