# syntax=docker/dockerfile:1.7
# Reproducible multi-target container definitions for Vision Inference Benchmark.
#
# Targets:
#   - cpu  (default): python:3.11.11-slim-bookworm + CPU-only PyTorch 2.14.1+cpu + ONNX Runtime CPU 1.23.2
#   - cuda          : nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 + PyTorch 2.14.1+cu126
#                     + ONNX Runtime GPU 1.23.2 + nvidia-ml-py 13.620.70 (CUDA 12.6 + cuDNN 9)
#
# Build examples:
#   docker build --target cpu  -t vision-inference-benchmark:cpu  .
#   docker build --target cuda -t vision-inference-benchmark:cuda .

# ==============================================================================
# TARGET 1: NVIDIA CUDA 12.6 GPU Image (Builder + Minimal Runtime)
# ==============================================================================
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 AS cuda-builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-pip \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /tmp/build
COPY pyproject.toml LICENSE README.md ./
COPY constraints/cuda.txt ./constraints/cuda.txt

# Install pinned third-party CUDA stack first so Docker layer caching survives src/ edits
RUN pip install --no-cache-dir --upgrade "pip>=24.0,<26" "setuptools>=68.0" "wheel" \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu126 \
        -c constraints/cuda.txt \
        torch torchvision onnx onnxruntime-gpu nvidia-ml-py \
        numpy pandas scipy matplotlib pillow PyYAML psutil

COPY src ./src
COPY scripts/check_env_consistency.py ./scripts/check_env_consistency.py

RUN pip install --no-cache-dir --no-deps . \
    && python scripts/check_env_consistency.py --variant cuda \
    && find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} +


FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 AS cuda

ARG BENCH_UID=10001
ARG BENCH_GID=10001

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    HOME=/tmp/bench-home \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    VISION_BENCH_BUILD_METADATA_PATH=/etc/vision-bench/build-metadata.json

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cuda-builder /opt/venv /opt/venv

# Make PyTorch-bundled cuDNN/CUDA libs discoverable alongside base CUDA 12.6 runtime libs
RUN python -c "import glob, pathlib; libs = sorted(set(str(pathlib.Path(p).parent) for p in glob.glob('/opt/venv/lib/python*/site-packages/nvidia/*/lib/*.so*'))); pathlib.Path('/etc/ld.so.conf.d/vision-bench-cuda.conf').write_text('\n'.join(libs) + '\n', encoding='utf-8')" \
    && ldconfig

WORKDIR /workspace
COPY configs ./configs
COPY constraints/cuda.txt ./constraints/cuda.txt
COPY scripts/check_env_consistency.py scripts/verify_smoke_outputs.py ./scripts/
COPY docker/entrypoint.sh /usr/local/bin/vision-bench-entrypoint

# Declare dynamic build-metadata args late so apt-get and venv copy layers stay cached across commits.
ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=unknown
ARG GIT_BRANCH=unknown
ARG IMAGE_TAG=vision-inference-benchmark:cuda
ARG BUILD_DATE_UTC=unknown

LABEL org.opencontainers.image.title="Vision Inference Benchmark (CUDA 12.6)" \
      org.opencontainers.image.description="Reproducible vision inference benchmarking, numerical reliability, and GPU telemetry suite (NVIDIA CUDA 12.6 runtime)." \
      org.opencontainers.image.source="https://github.com/louielau0610/vision-inference-benchmark" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.created="${BUILD_DATE_UTC}" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.licenses="MIT"

RUN sed -i 's/\r$//' /usr/local/bin/vision-bench-entrypoint \
    && chmod 0755 /usr/local/bin/vision-bench-entrypoint \
    && mkdir -p /etc/vision-bench /workspace/outputs /workspace/data /workspace/cache \
    && BUILD_GIT_COMMIT="${GIT_COMMIT}" \
       BUILD_GIT_DIRTY="${GIT_DIRTY}" \
       BUILD_GIT_BRANCH="${GIT_BRANCH}" \
       BUILD_IMAGE_TAG="${IMAGE_TAG}" \
       BUILD_DATE_UTC="${BUILD_DATE_UTC}" \
       python -c "import hashlib, json, os, pathlib, sys; cpath = pathlib.Path('/workspace/constraints/cuda.txt'); dirty_raw = os.environ.get('BUILD_GIT_DIRTY', 'unknown').lower(); dirty = True if dirty_raw == 'true' else (False if dirty_raw == 'false' else None); meta = {'source_git_commit': os.environ.get('BUILD_GIT_COMMIT', 'unknown'), 'source_git_dirty': dirty, 'source_git_branch': os.environ.get('BUILD_GIT_BRANCH', 'unknown'), 'image_tag': os.environ.get('BUILD_IMAGE_TAG', 'vision-inference-benchmark:cuda'), 'image_variant': 'cuda', 'base_image': 'nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04', 'constraints_file': 'constraints/cuda.txt', 'constraints_sha256': hashlib.sha256(cpath.read_bytes()).hexdigest(), 'build_date_utc': os.environ.get('BUILD_DATE_UTC', 'unknown'), 'python_version_at_build': sys.version.split()[0]}; pathlib.Path('/etc/vision-bench/build-metadata.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n', encoding='utf-8')" \
    && if ! getent group "${BENCH_GID}" >/dev/null; then groupadd -g "${BENCH_GID}" benchuser; fi \
    && if ! getent passwd "${BENCH_UID}" >/dev/null; then useradd -m -u "${BENCH_UID}" -g "${BENCH_GID}" -s /bin/bash benchuser; fi \
    && chown -R "${BENCH_UID}:${BENCH_GID}" /workspace \
    && chmod -R a+rX /etc/vision-bench /workspace/configs /workspace/constraints /workspace/scripts

USER ${BENCH_UID}:${BENCH_GID}
ENTRYPOINT ["/usr/local/bin/vision-bench-entrypoint"]
CMD ["--help"]

# Optional compiler toolchain for Experiment H. Keep the ordinary CUDA runtime lean.
FROM cuda AS cuda-compile
USER root
RUN apt-get update && apt-get install -y --no-install-recommends build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/*
ENV TORCHINDUCTOR_CACHE_DIR=/tmp/vision-inductor TRITON_CACHE_DIR=/tmp/vision-triton
USER ${BENCH_UID}:${BENCH_GID}

# ==============================================================================
# TARGET 2: CPU-Only Image (Default Build Target — Zero CUDA Dependencies)
# ==============================================================================
FROM python:3.11.11-slim-bookworm AS cpu-builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /tmp/build
COPY pyproject.toml LICENSE README.md ./
COPY constraints/cpu.txt ./constraints/cpu.txt

# Install pinned third-party CPU stack first so Docker layer caching survives src/ edits
RUN pip install --no-cache-dir --upgrade "pip>=24.0,<26" "setuptools>=68.0" "wheel" \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -c constraints/cpu.txt \
        torch torchvision onnx onnxruntime \
        numpy pandas scipy matplotlib pillow PyYAML psutil

COPY src ./src
COPY scripts/check_env_consistency.py ./scripts/check_env_consistency.py

RUN pip install --no-cache-dir --no-deps . \
    && python scripts/check_env_consistency.py --variant cpu \
    && find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} +


FROM python:3.11.11-slim-bookworm AS cpu

ARG BENCH_UID=1000
ARG BENCH_GID=1000

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/cache \
    TORCH_HOME=/tmp/torch \
    HOME=/tmp/bench-home \
    VISION_BENCH_BUILD_METADATA_PATH=/etc/vision-bench/build-metadata.json

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cpu-builder /opt/venv /opt/venv

WORKDIR /workspace
COPY configs ./configs
COPY constraints/cpu.txt ./constraints/cpu.txt
COPY scripts/check_env_consistency.py scripts/verify_smoke_outputs.py ./scripts/
COPY docker/entrypoint.sh /usr/local/bin/vision-bench-entrypoint

# Declare dynamic build-metadata args late so apt-get and venv copy layers stay cached across commits.
ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=unknown
ARG GIT_BRANCH=unknown
ARG IMAGE_TAG=vision-inference-benchmark:cpu
ARG BUILD_DATE_UTC=unknown

LABEL org.opencontainers.image.title="Vision Inference Benchmark (CPU)" \
      org.opencontainers.image.description="Reproducible CPU-only vision inference benchmarking, numerical reliability, and artifact provenance suite." \
      org.opencontainers.image.source="https://github.com/louielau0610/vision-inference-benchmark" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.created="${BUILD_DATE_UTC}" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.licenses="MIT"

RUN sed -i 's/\r$//' /usr/local/bin/vision-bench-entrypoint \
    && chmod 0755 /usr/local/bin/vision-bench-entrypoint \
    && mkdir -p /etc/vision-bench /workspace/outputs /workspace/data /workspace/cache \
    && BUILD_GIT_COMMIT="${GIT_COMMIT}" \
       BUILD_GIT_DIRTY="${GIT_DIRTY}" \
       BUILD_GIT_BRANCH="${GIT_BRANCH}" \
       BUILD_IMAGE_TAG="${IMAGE_TAG}" \
       BUILD_DATE_UTC="${BUILD_DATE_UTC}" \
       python -c "import hashlib, json, os, pathlib, sys; cpath = pathlib.Path('/workspace/constraints/cpu.txt'); dirty_raw = os.environ.get('BUILD_GIT_DIRTY', 'unknown').lower(); dirty = True if dirty_raw == 'true' else (False if dirty_raw == 'false' else None); meta = {'source_git_commit': os.environ.get('BUILD_GIT_COMMIT', 'unknown'), 'source_git_dirty': dirty, 'source_git_branch': os.environ.get('BUILD_GIT_BRANCH', 'unknown'), 'image_tag': os.environ.get('BUILD_IMAGE_TAG', 'vision-inference-benchmark:cpu'), 'image_variant': 'cpu', 'base_image': 'python:3.11.11-slim-bookworm', 'constraints_file': 'constraints/cpu.txt', 'constraints_sha256': hashlib.sha256(cpath.read_bytes()).hexdigest(), 'build_date_utc': os.environ.get('BUILD_DATE_UTC', 'unknown'), 'python_version_at_build': sys.version.split()[0]}; pathlib.Path('/etc/vision-bench/build-metadata.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n', encoding='utf-8')" \
    && if ! getent group "${BENCH_GID}" >/dev/null; then groupadd -g "${BENCH_GID}" benchuser; fi \
    && if ! getent passwd "${BENCH_UID}" >/dev/null; then useradd -m -u "${BENCH_UID}" -g "${BENCH_GID}" -s /bin/bash benchuser; fi \
    && chown -R "${BENCH_UID}:${BENCH_GID}" /workspace \
    && chmod -R a+rX /etc/vision-bench /workspace/configs /workspace/constraints /workspace/scripts

USER ${BENCH_UID}:${BENCH_GID}
ENTRYPOINT ["/usr/local/bin/vision-bench-entrypoint"]
CMD ["--help"]
