# Deployment & Container Operations Guide

This guide covers reproducible CPU-only and NVIDIA CUDA 12.6 container deployments, pinned dependency constraints, host directory mounting, offline smoke testing, and environment diagnostics on Linux.

---

## 1. Prerequisites

### CPU-Only Path
- Linux (x86_64) or macOS/Windows with Docker Engine 24+ (BuildKit enabled)
- `make` and `bash` (optional; raw `docker` commands are listed below)

### NVIDIA GPU Path
- Linux host with an NVIDIA GPU and compatible host driver (CUDA 12.6+ driver support, e.g., R560+)
- Docker Engine 24+ with **NVIDIA Container Toolkit** (`nvidia-ctk`) configured and verified:
  ```bash
  docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
  ```
- Neither the CPU nor GPU workflow requires `--privileged` containers or mounting `/var/run/docker.sock`.

---

## 2. Two-Command Quick Start

### CPU-Only Path (Offline Synthetic Inference + Report + Provenance)
```bash
git clone https://github.com/louielau0610/vision-inference-benchmark.git
cd vision-inference-benchmark
make docker-quickstart
```

`make docker-quickstart` automatically:
1. Builds `vision-inference-benchmark:cpu` (`python:3.11.11-slim-bookworm`, PyTorch `2.14.1+cpu`, Torchvision `0.29.1+cpu`, ONNX Runtime `1.23.2` CPU, zero CUDA dependencies).
2. Runs `vision-bench doctor` inside the container with `--network none`.
3. Runs offline synthetic inference (`configs/docker_cpu_smoke.yaml`: Experiments A, C, and D across PyTorch Eager and ONNX Runtime CPU).
4. Generates `report.md` and SVG/PNG figures (`MPLBACKEND=Agg`, headless-safe).
5. Audits SHA-256 checksums via `vision-bench provenance` and validates JSON/CSV/figure content and non-root host permissions via `scripts/verify_smoke_outputs.py`.

### NVIDIA CUDA 12.6 GPU Path (Strict GPU Verification — No Silent CPU Fallback)
```bash
git clone https://github.com/louielau0610/vision-inference-benchmark.git
cd vision-inference-benchmark
make docker-smoke-gpu
```

`make docker-smoke-gpu` automatically:
1. Builds `vision-inference-benchmark:cuda` (`nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04`, Python 3.12, PyTorch `2.14.1+cu126`, Torchvision `0.29.1+cu126`, ONNX Runtime GPU `1.23.2`, `nvidia-ml-py 13.620.70`).
2. Runs strict hardware diagnostics: `vision-bench doctor --require-cuda --require-onnx-cuda --require-telemetry`. Exits non-zero immediately if GPU visibility, real CUDA matmul/event timing, live ONNX Runtime `CUDAExecutionProvider` execution, or read-only NVML telemetry fails.
3. Executes lightweight GPU smoke experiments (`configs/docker_gpu_smoke.yaml`: PyTorch CUDA FP32/FP16 AMP + ONNX Runtime `CUDAExecutionProvider` FP32/FP16 Cast with `strict_no_cpu_fallback: true`).
4. Generates `report.md`, verifies provenance, and writes a machine-readable verification summary (`outputs/gpu_smoke/gpu_smoke_summary.json`).

---

## 3. Dependency Isolation & Pinned Constraints

Dependency variants are strictly separated under `constraints/`:

| Constraint File | Target | Base Image / Python | Key Pinned Packages |
|---|---|---|---|
| `constraints/cpu.txt` | CPU-only runtime | `python:3.11.11-slim-bookworm` (Python 3.11) | `torch==2.14.1+cpu`, `torchvision==0.29.1+cpu`, `onnxruntime==1.23.2`, `onnx==1.24.0` |
| `constraints/cuda.txt` | NVIDIA CUDA 12.6 GPU | `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04` (Python 3.12) | `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `onnxruntime-gpu==1.23.2`, `nvidia-ml-py==13.620.70` |
| `constraints/dev.txt` | Lint & test tooling | Python 3.11 / 3.12 | `pytest==9.2.0`, `pytest-cov==7.1.0`, `ruff==0.17.8` |

- **Why `onnxruntime-gpu==1.23.2`**: `onnxruntime-gpu` 1.23.2 targets CUDA 12 + cuDNN 9 (matching `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04` and `torch==2.14.1+cu126`), whereas `onnxruntime-gpu >= 1.31` targets CUDA 13.
- **Single-Variant Guard**: `scripts/check_env_consistency.py` runs inside every Docker build (`--variant cpu` / `--variant cuda`) alongside `pip check`, guaranteeing `onnxruntime` and `onnxruntime-gpu` are never co-installed and CPU wheels never overwrite CUDA wheels.
- **Stdlib-Only Provenance Path**: Auditing artifacts without PyTorch remains unchanged:
  ```bash
  pip install --no-deps -e .
  vision-bench provenance --input results/full_gpu
  ```
- **Updating Constraints**: Edit the target file in `constraints/`, verify wheel compatibility for the target Python/CUDA matrix, rebuild with `make docker-build-cpu` / `make docker-build-gpu` (which enforces `pip check` and `check_env_consistency.py`), and re-run the corresponding smoke workflow.

---

## 4. Docker Build, Run, Volume Mounts & Non-Root Permissions

### Explicit `docker build` Commands (with Build-Time Metadata)
```bash
GIT_COMMIT="$(git rev-parse HEAD)"
GIT_BRANCH="$(git symbolic-ref --short HEAD)"
GIT_DIRTY="$(test -n "$(git status --porcelain)" && echo true || echo false)"
BUILD_DATE_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# CPU image (default target)
docker build --target cpu -t vision-inference-benchmark:cpu \
  --build-arg GIT_COMMIT="$GIT_COMMIT" \
  --build-arg GIT_DIRTY="$GIT_DIRTY" \
  --build-arg GIT_BRANCH="$GIT_BRANCH" \
  --build-arg IMAGE_TAG="vision-inference-benchmark:cpu" \
  --build-arg BUILD_DATE_UTC="$BUILD_DATE_UTC" .

# NVIDIA CUDA 12.6 image
docker build --target cuda -t vision-inference-benchmark:cuda \
  --build-arg GIT_COMMIT="$GIT_COMMIT" \
  --build-arg GIT_DIRTY="$GIT_DIRTY" \
  --build-arg GIT_BRANCH="$GIT_BRANCH" \
  --build-arg IMAGE_TAG="vision-inference-benchmark:cuda" \
  --build-arg BUILD_DATE_UTC="$BUILD_DATE_UTC" .
```

### Non-Root Permissions & Volume Mounts
- Both container images run as a non-root user (`USER ${BENCH_UID}:${BENCH_GID}`).
- On Linux hosts, pass `--user "$(id -u):$(id -g)"` and pre-create host mount directories (`mkdir -p outputs data cache`) so generated JSON, CSV, PNG, SVG, and Markdown files are owned directly by your host user (never root-owned).
- Container cache directories (`HOME=/tmp/bench-home`, `MPLCONFIGDIR=/tmp/matplotlib`, `XDG_CACHE_HOME=/tmp/cache`, `TORCH_HOME=/tmp/torch`) live under `/tmp` so arbitrary host UIDs work cleanly without permission errors.
- Historical results (`results/full_gpu/`, `results/baseline_stability/`, `results/baseline_stability_g6/`, `results/linux_docker_validation/`) are mounted **read-only** (`:ro`) for verification and protected in code against accidental overwrite:
  ```bash
  make docker-verify
  ```

### Configurable Variables (`Makefile` and `scripts/docker_smoke_test.sh`)
All Docker targets accept overrides for `OUTPUT_DIR`, `DATA_DIR`, `CACHE_DIR`, `CONFIG`, `GPU_CONFIG`, `DEVICE`, `IMAGE_TAG`, and `GPU_IMAGE_TAG`:
```bash
make docker-quickstart OUTPUT_DIR="outputs/custom run" IMAGE_TAG=vision-inference-benchmark:cpu
make docker-report OUTPUT_DIR="outputs/custom run"
```

### Docker Compose
```bash
# CPU offline diagnostics and smoke benchmark
docker compose run --rm bench-cpu doctor
docker compose run --rm bench-cpu run --config configs/docker_cpu_smoke.yaml --output-dir /workspace/outputs/compose_cpu

# GPU strict diagnostics (requires NVIDIA Container Toolkit)
docker compose --profile gpu run --rm bench-gpu doctor --require-cuda --require-onnx-cuda --require-telemetry
```

---

## 5. Native Installation (Without Docker)

```bash
python3.11 -m venv .venv
source .venv/bin/activate

# CPU-only native install
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -c constraints/cpu.txt -e ".[onnx]"

# CUDA 12.6 native install (Linux / Windows with compatible NVIDIA driver)
# pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
#   -c constraints/cuda.txt -e ".[onnx-gpu,telemetry]"

python scripts/check_env_consistency.py --variant auto
vision-bench doctor
```

---

## 6. Container Provenance & Build vs. Runtime Metadata

`.git` is excluded via `.dockerignore` and is never copied into container images. Instead, Docker build arguments are recorded at image build time into `/etc/vision-bench/build-metadata.json` alongside OCI image labels and the SHA-256 hash of `constraints/cpu.txt` or `constraints/cuda.txt`.

Every experiment executed inside a container records cleanly separated `deployment_context.build_metadata` and `deployment_context.runtime_metadata` inside `runs/<run_id>/provenance.json` and `provenance_ref`:
- **Build-time**: `image_tag`, `image_variant`, `base_image`, `constraints_file`, `constraints_sha256`, `build_date_utc`, `source_git_commit`, `source_git_dirty`, `source_git_branch`.
- **Runtime**: `in_container`, `container_runtime`, `uid`, `gid`, `non_root`, `requested_device`, `effective_device`, `requested_backends`, `effective_backends`, `resolved_packages`.
- Missing values are explicitly recorded as `unavailable` / `null`; credentials, tokens, and arbitrary environment variables are never collected.

---

## 7. Known Limitations

- **Synthetic Smoke vs. Published GPU Benchmarks**: Container smoke workflows (`docker_cpu_smoke.yaml`, `docker_gpu_smoke.yaml`) use deterministic synthetic inputs and `pretrained: false` so they run quickly and completely offline (`--network none`). Their latency numbers validate pipeline correctness and must not be conflated with published real-dataset RTX 4060 results in `results/`.
- **Public CI Scope**: GitHub-hosted Ubuntu runners execute real CPU container builds and offline inference (`Docker CPU Integration`), plus negative GPU failure checks (`--require-cuda` exits non-zero). Hardware GPU container validation requires an NVIDIA GPU host (manual workflow `.github/workflows/gpu_manual.yml` or local `make docker-smoke-gpu`).
- **TensorRT**: `TensorRTBackend` is optional and not bundled in the default CUDA image; it reports `unsupported` cleanly unless `tensorrt` is explicitly installed.
