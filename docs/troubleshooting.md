# Troubleshooting Guide

Common deployment, GPU/CUDA, ONNX Runtime, NVML telemetry, permission, and artifact provenance failures — with exact diagnostics and fixes.

---

## 1. CUDA & NVIDIA Container Toolkit

### `doctor --require-cuda` or `run --device cuda` exits with code `2`
- **Symptom**: `CUDA device requested, but torch.cuda.is_available() is False` or `[FAIL] cuda_visibility`.
- **Cause**: Running inside the CPU-only image (`vision-inference-benchmark:cpu`), running without `--gpus all`, or missing NVIDIA Container Toolkit on the host.
- **Fix**:
  1. Confirm you built and invoked the CUDA image (`make docker-build-gpu` / `vision-inference-benchmark:cuda`).
  2. Verify Docker GPU passthrough directly:
     ```bash
     docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
     ```
  3. On Linux, install and configure `nvidia-container-toolkit` (`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`).
  4. The framework intentionally refuses silent fallback to CPU when CUDA is explicitly requested.

### Host `nvidia-smi` succeeds, but `torch.cuda.is_available()` is `False`
- **Cause**: CPU-only PyTorch wheel (`+cpu`) was installed, or the host NVIDIA driver is too old for the container's CUDA 12.6 runtime.
- **Fix**: Run `python scripts/check_env_consistency.py --variant cuda` to verify `torch.version.cuda == "12.6"` and confirm the host driver supports CUDA 12.6+.

---

## 2. ONNX Runtime GPU & Silent Fallback

### `[FAIL] dependency_consistency`: Both `onnxruntime` and `onnxruntime-gpu` installed
- **Cause**: Installing both CPU `onnxruntime` and `onnxruntime-gpu` in the same Python environment corrupts provider discovery because both write to the `onnxruntime` package namespace.
- **Fix**:
  ```bash
  pip uninstall -y onnxruntime onnxruntime-gpu
  # For GPU:
  pip install -c constraints/cuda.txt onnxruntime-gpu
  # For CPU:
  pip install -c constraints/cpu.txt onnxruntime
  python scripts/check_env_consistency.py --variant auto
  ```

### `CUDAExecutionProvider` listed, but initialization fails (`libcudnn` / `libcudart` not found or IR version error)
- **Cause**:
  1. Installing `onnxruntime-gpu >= 1.31` (built for CUDA 13) inside a CUDA 12.6 environment.
  2. Missing cuDNN 9 runtime libraries in `LD_LIBRARY_PATH`.
- **Fix**: Use the pinned CUDA 12.6 stack (`constraints/cuda.txt`, `onnxruntime-gpu==1.23.2` + `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04`) and re-verify with:
  ```bash
  vision-bench doctor --require-cuda --require-onnx-cuda
  ```

### `SilentFallbackError`: ONNX Runtime fell back to `CPUExecutionProvider`
- **Cause**: `CUDAExecutionProvider` failed during session initialization and ONNX Runtime silently fell back to CPU.
- **Fix**: This is an intentional guard. Run `vision-bench doctor --require-onnx-cuda` to surface the exact provider initialization error rather than benchmarking CPU under a GPU label.

---

## 3. NVML Telemetry Errors

### `nvml_telemetry` reports `permission_denied` or `driver_or_library_unavailable`
- **Cause**:
  - `nvidia-ml-py` is not installed (`missing_package`),
  - Container lacks `NVIDIA_DRIVER_CAPABILITIES=compute,utility` (`libnvidia-ml.so` not injected), or
  - Restricted host security policy denies NVML device queries (`permission_denied`).
- **Fix**:
  - Verify `NVIDIA_DRIVER_CAPABILITIES=compute,utility` is set (included by default in `Dockerfile` target `cuda`) and `--gpus all` is passed.
  - Note: Laptop GPUs legitimately return `null` (`NVMLError_NotSupported`) for individual fields such as `power_limit_w`; this does **not** fail telemetry checks and is recorded honestly as `null`.

---

## 4. Filesystem, Permissions & Protected Historical Directories

### `Refusing to write into protected historical results directory`
- **Cause**: `results/full_gpu`, `results/baseline_stability`, and `results/baseline_stability_g6` contain published, checksum-verified artifacts and are protected against accidental overwrite.
- **Fix**: Pass an isolated output directory (`--output-dir outputs/my_run` or `OUTPUT_DIR=outputs/my_run`).

### `Permission denied` writing to mounted `/workspace/outputs` or root-owned files on host
- **Cause**: Container ran with a UID that does not own the host bind-mount directory, or host directory was created by Docker as `root`.
- **Fix**:
  1. Pre-create the host directory before running Docker: `mkdir -p outputs/my_run`.
  2. Pass `--user "$(id -u):$(id -g)"` on Linux (handled automatically by `scripts/docker_smoke_test.sh` and `Makefile`).
  3. Confirm `MPLCONFIGDIR=/tmp/matplotlib` and `HOME=/tmp/bench-home` remain set so matplotlib and PyTorch caches write inside `/tmp`.

### Matplotlib errors on headless Linux (`TclError: no display name` / Qt plugin error)
- **Cause**: Interactive GUI backend selected on a server without `$DISPLAY`.
- **Fix**: `vision_bench.visualization.style` sets `Agg` before importing `pyplot` when `MPLBACKEND` is unset, and Docker images set `MPLBACKEND=Agg`. If you override `MPLBACKEND`, ensure it is `Agg`.

---

## 5. Artifact Provenance & Integrity Verification

### `ProvenanceIntegrityError` or `vision-bench provenance` exits with code `2`
- **Cause**: An active artifact's SHA-256 or byte size differs from `suite_manifest.json` / `runs/<run_id>/provenance.json`, an active artifact is missing, or CRLF line endings were introduced on Windows.
- **Fix**:
  1. Check `git status` and `git diff` to see whether a published result was modified accidentally; restore with `git checkout -- results/`.
  2. Confirm `.gitattributes` LF rules are active (`git config core.autocrlf` does not override `.gitattributes` for tracked files).
  3. To inspect a damaged directory without overwriting verified formal outputs, run:
     ```bash
     vision-bench report --input <dir> --allow-unverified
     ```
     This writes to `report_unverified.md` and `figures_unverified/` with an explicit `UNVERIFIED DIAGNOSTIC REPORT` banner.
