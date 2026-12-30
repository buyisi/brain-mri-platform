# 默认选 CPU 版本，演示机不需要 NVIDIA 驱动。模型在运行时只读挂载。
FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MRI_DEVICE=cpu PIP_DEFAULT_TIMEOUT=100
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY training/requirements.txt training/
COPY imaging/requirements.txt imaging/
COPY model-service/requirements.txt model-service/
RUN --mount=type=cache,target=/root/.cache/pip pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
RUN --mount=type=cache,target=/root/.cache/pip pip install -r model-service/requirements.txt
COPY training/__init__.py training/model.py training/dataset.py training/context.py training/multiclass.py training/web_weights.py training/
COPY model-service/main.py model-service/inference.py model-service/jobs.py model-service/mri_arrays.py model-service/preview.py model-service/
COPY model-service/surface.py model-service/
WORKDIR /app/model-service

# 只把通过 Pytest 的代码交给最终镜像，测试依赖保留在独立构建层。
FROM runtime AS checks
COPY model-service/requirements-test.txt ./
RUN pip install --no-cache-dir -r requirements-test.txt
COPY model-service/test_*.py ./
COPY imaging/*.py /app/imaging/
RUN python -m pytest -q . /app/imaging && touch /passed

FROM runtime
COPY --from=checks /passed /app/tests-passed
USER 10001:10001
EXPOSE 8000
CMD ["python","-m","uvicorn","main:app","--host","0.0.0.0","--port","8000","--workers","1"]
