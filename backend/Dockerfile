# 从仓库根目录构建。构建阶段先运行 JUnit，再产生可执行 JAR。
FROM maven:3.9-eclipse-temurin-17 AS build
WORKDIR /src
COPY backend/pom.xml ./
COPY backend/src/ ./src/
RUN --mount=type=cache,target=/root/.m2 mvn -B -ntp package

# Java 在本容器内调用轻量 Python 解码器，神经网络单独运行在 model 中。
FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*
COPY imaging/requirements.txt imaging/
COPY preprocessing/requirements.txt preprocessing/
RUN python -m venv model-service/.venv \
    && model-service/.venv/bin/pip install --no-cache-dir -r imaging/requirements.txt -r preprocessing/requirements.txt
COPY preprocessing/__init__.py preprocessing/pipeline.py preprocessing/upload.py preprocessing/
COPY imaging/dicom_reader.py imaging/demo.py imaging/study.py imaging/
COPY model-service/mri_arrays.py model-service/preview.py model-service/
COPY --from=build /src/target/boot/brain-mri-backend-*.jar app.jar
RUN mkdir -p /app/storage /app/outputs/step3/test && chown 10001:10001 /app/storage
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["java","-Dfile.encoding=UTF-8","-jar","app.jar"]
