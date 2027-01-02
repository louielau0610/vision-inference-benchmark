#!/usr/bin/env bash
# End-to-end Docker smoke test and quickstart runner for CPU (offline) and NVIDIA CUDA GPU paths.
# Safe with spaces in paths, enforces non-root execution, and guards historical published results.
set -euo pipefail

# Prevent Git Bash / MSYS2 on Windows from rewriting container paths like /workspace/outputs
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

MODE="cpu-quickstart"
OUTPUT_DIR="${OUTPUT_DIR:-}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data}"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/cache}"
CONFIG="${CONFIG:-}"
DEVICE="${DEVICE:-}"
IMAGE_TAG="${IMAGE_TAG:-}"
SKIP_BUILD="${SKIP_BUILD:-0}"

usage() {
  cat <<'EOF'
Usage: scripts/docker_smoke_test.sh [OPTIONS]

Modes (--mode):
  cpu-quickstart     Build/reuse CPU image, run offline doctor + synthetic benchmark + report + provenance.
  cpu-smoke          Alias for cpu-quickstart with compact offline smoke config.
  gpu-smoke          Build/reuse CUDA 12.6 image, verify GPU/CUDA/ORT-CUDA/NVML (no silent CPU fallback),
                     run lightweight GPU smoke benchmark + report + provenance.
  verify-historical  Read-only provenance verification of committed results/full_gpu,
                     results/baseline_stability, results/baseline_stability_g6 and results/linux_docker_validation.

Options:
  --mode <mode>          Execution mode (default: cpu-quickstart).
  --output-dir <dir>     Host output directory (default: outputs/<mode>; historical results/ dirs refused).
  --data-dir <dir>       Host dataset directory (default: ./data).
  --cache-dir <dir>      Host cache directory (default: ./cache).
  --config <path>        Container-relative config path (e.g. configs/docker_cpu_smoke.yaml).
  --device <dev>         Device override (cpu or cuda).
  --image-tag <tag>      Docker image tag override.
  --skip-build           Skip `docker build` and reuse existing local image.
  -h, --help             Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --mode requires an argument." >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --output-dir requires an argument." >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --data-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --data-dir requires an argument." >&2; exit 2; }
      DATA_DIR="$2"
      shift 2
      ;;
    --cache-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --cache-dir requires an argument." >&2; exit 2; }
      CACHE_DIR="$2"
      shift 2
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "ERROR: --config requires an argument." >&2; exit 2; }
      CONFIG="$2"
      shift 2
      ;;
    --device)
      [[ $# -ge 2 ]] || { echo "ERROR: --device requires an argument." >&2; exit 2; }
      DEVICE="$2"
      shift 2
      ;;
    --image-tag)
      [[ $# -ge 2 ]] || { echo "ERROR: --image-tag requires an argument." >&2; exit 2; }
      IMAGE_TAG="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option '$1'." >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  cpu-quickstart|cpu-smoke)
    TARGET="cpu"
    IMAGE_TAG="${IMAGE_TAG:-vision-inference-benchmark:cpu}"
    CONFIG="${CONFIG:-configs/docker_cpu_smoke.yaml}"
    DEVICE="${DEVICE:-cpu}"
    OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/${MODE}}"
    ;;
  gpu-smoke)
    TARGET="cuda"
    IMAGE_TAG="${IMAGE_TAG:-vision-inference-benchmark:cuda}"
    CONFIG="${CONFIG:-configs/docker_gpu_smoke.yaml}"
    DEVICE="${DEVICE:-cuda}"
    OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/gpu_smoke}"
    ;;
  verify-historical)
    TARGET="cpu"
    IMAGE_TAG="${IMAGE_TAG:-vision-inference-benchmark:cpu}"
    OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/verify_historical}"
    ;;
  *)
    echo "ERROR: Unsupported mode '$MODE'." >&2
    exit 2
    ;;
esac

# Resolve an absolute normalized path without creating nonexistent directories.
resolve_norm_path() {
  local p="$1"
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$p" 2>/dev/null && return 0
  fi
  local suffix=""
  local cur="$p"
  while [[ ! -d "$cur" ]]; do
    local base="${cur##*/}"
    suffix="/${base}${suffix}"
    local parent="${cur%/*}"
    if [[ "$parent" == "$cur" ]]; then
      cur="."
      break
    fi
    cur="${parent:-/}"
  done
  printf '%s%s\n' "$(cd -- "$cur" && pwd)" "$suffix"
}

# Protect published historical result directories from accidental overwrite (without creating target_dir first).
check_not_protected_historical() {
  local target_dir="$1"
  local norm_target
  norm_target="$(resolve_norm_path "$target_dir")"
  for protected_sub in full_gpu baseline_stability baseline_stability_g6 linux_docker_validation; do
    local pdir="${REPO_ROOT}/results/${protected_sub}"
    if [[ -d "$pdir" ]]; then
      local norm_p
      norm_p="$(cd -- "$pdir" && pwd)"
      if [[ "$norm_target" == "$norm_p" || "$norm_target" == "${norm_p}/"* ]]; then
        echo "ERROR: Refusing to write smoke/quickstart outputs into protected historical directory '${target_dir}'." >&2
        exit 2
      fi
    fi
  done
}

# Build metadata passed via Docker build args (never copying .git into images)
git_commit="unknown"
git_dirty="unknown"
git_branch="unknown"
if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git_commit="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || printf 'unknown')"
  git_branch="$(git -C "${REPO_ROOT}" symbolic-ref --short HEAD 2>/dev/null || printf 'detached')"
  if [[ -n "$(git -C "${REPO_ROOT}" status --porcelain 2>/dev/null || true)" ]]; then
    git_dirty="true"
  else
    git_dirty="false"
  fi
fi
build_date_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || printf 'unknown')"

# Resolve non-root host UID:GID on Linux/macOS (Docker Desktop on Windows handles bind ownership via WSL2)
DOCKER_USER_ARGS=()
if [[ "$(uname -s)" == "Linux" ]]; then
  DOCKER_USER_ARGS=(--user "$(id -u):$(id -g)")
fi

build_image_if_needed() {
  if [[ "$SKIP_BUILD" -eq 1 ]]; then
    echo "=== Skipping docker build (--skip-build); using existing image '${IMAGE_TAG}' ==="
    return 0
  fi
  echo "=== Building Docker image '${IMAGE_TAG}' (target=${TARGET}, git=${git_commit:0:12}, dirty=${git_dirty}) ==="
  docker build \
    --target "${TARGET}" \
    --tag "${IMAGE_TAG}" \
    --build-arg "GIT_COMMIT=${git_commit}" \
    --build-arg "GIT_DIRTY=${git_dirty}" \
    --build-arg "GIT_BRANCH=${git_branch}" \
    --build-arg "IMAGE_TAG=${IMAGE_TAG}" \
    --build-arg "BUILD_DATE_UTC=${build_date_utc}" \
    "${REPO_ROOT}"
}

build_image_if_needed

if [[ "$MODE" == "verify-historical" ]]; then
  echo "=== Verifying committed historical artifacts (read-only mount, offline) ==="
  for suite in full_gpu baseline_stability baseline_stability_g6 linux_docker_validation; do
    echo "--- Auditing results/${suite} ---"
    docker run --rm --init --network none \
      "${DOCKER_USER_ARGS[@]}" \
      -v "${REPO_ROOT}/results:/workspace/historical_results:ro" \
      "${IMAGE_TAG}" \
      provenance --input "/workspace/historical_results/${suite}"
  done
  echo "All 4 historical suites verified cleanly inside container (read-only)."
  exit 0
fi

check_not_protected_historical "${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}" "${DATA_DIR}" "${CACHE_DIR}"
ABS_OUTPUT="$(cd -- "${OUTPUT_DIR}" && pwd)"
ABS_DATA="$(cd -- "${DATA_DIR}" && pwd)"
ABS_CACHE="$(cd -- "${CACHE_DIR}" && pwd)"

if [[ "$MODE" == "cpu-quickstart" || "$MODE" == "cpu-smoke" ]]; then
  echo "=== [1/5] CPU Environment Diagnostics (offline, --network none) ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    -v "${ABS_DATA}:/workspace/data" \
    -v "${ABS_CACHE}:/workspace/cache" \
    "${IMAGE_TAG}" \
    doctor --output-dir /workspace/outputs --json-out /workspace/outputs/environment.json

  echo "=== [2/5] Offline Synthetic CPU Benchmark (${CONFIG}, --network none) ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    -v "${ABS_DATA}:/workspace/data" \
    -v "${ABS_CACHE}:/workspace/cache" \
    "${IMAGE_TAG}" \
    run --config "${CONFIG}" --device "${DEVICE}" --output-dir /workspace/outputs --data-dir /workspace/data

  echo "=== [3/5] Generating Formal Report & Figures (offline, --network none) ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    "${IMAGE_TAG}" \
    report --input /workspace/outputs --figures-dir /workspace/outputs/figures

  echo "=== [4/5] Verifying Artifact Provenance & Checksums (offline, --network none) ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs:ro" \
    "${IMAGE_TAG}" \
    provenance --input /workspace/outputs

  echo "=== [5/5] Content, Figure, Build-Metadata & Permission Verification ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    --entrypoint python \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    "${IMAGE_TAG}" \
    /workspace/scripts/verify_smoke_outputs.py \
      --output-dir /workspace/outputs \
      --expected-device cpu \
      --expected-model mobilenet_v3_large \
      --expected-min-trials 3 \
      --expected-experiments exp_a_batch_scaling,exp_c_region_batching,exp_d_backend_comparison \
      --require-build-metadata \
      --summary-out /workspace/outputs/smoke_verification_summary.json

  # Confirm host user can read and write in the mounted output directory
  touch "${ABS_OUTPUT}/.host_write_ok" && rm -f "${ABS_OUTPUT}/.host_write_ok"

  echo ""
  echo "CPU Docker quickstart completed and verified successfully."
  echo "  Output directory : ${ABS_OUTPUT}"
  echo "  Environment JSON : ${ABS_OUTPUT}/environment.json"
  echo "  Markdown Report  : ${ABS_OUTPUT}/report.md"
  echo "  Figures          : ${ABS_OUTPUT}/figures/"
  echo "  Verification JSON: ${ABS_OUTPUT}/smoke_verification_summary.json"
  exit 0
fi

if [[ "$MODE" == "gpu-smoke" ]]; then
  echo "=== [1/5] Strict NVIDIA GPU Diagnostics (CUDA + ORT CUDA EP + NVML; no CPU fallback) ==="
  docker run --rm --init --gpus all --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    -v "${ABS_DATA}:/workspace/data" \
    -v "${ABS_CACHE}:/workspace/cache" \
    "${IMAGE_TAG}" \
    doctor --require-cuda --require-onnx-cuda --require-telemetry \
      --output-dir /workspace/outputs --json-out /workspace/outputs/environment.json

  echo "=== [2/5] Lightweight NVIDIA GPU Smoke Benchmark (${CONFIG}, --gpus all, --network none) ==="
  docker run --rm --init --gpus all --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    -v "${ABS_DATA}:/workspace/data" \
    -v "${ABS_CACHE}:/workspace/cache" \
    "${IMAGE_TAG}" \
    run --config "${CONFIG}" --device "${DEVICE}" --output-dir /workspace/outputs --data-dir /workspace/data

  echo "=== [3/5] Generating Formal GPU Smoke Report & Figures ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    "${IMAGE_TAG}" \
    report --input /workspace/outputs --figures-dir /workspace/outputs/figures

  echo "=== [4/5] Verifying GPU Smoke Artifact Provenance ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    -v "${ABS_OUTPUT}:/workspace/outputs:ro" \
    "${IMAGE_TAG}" \
    provenance --input /workspace/outputs

  echo "=== [5/5] Verifying CUDA Execution, ORT CUDA EP, Figures & Provenance ==="
  docker run --rm --init --network none \
    "${DOCKER_USER_ARGS[@]}" \
    --entrypoint python \
    -v "${ABS_OUTPUT}:/workspace/outputs" \
    "${IMAGE_TAG}" \
    /workspace/scripts/verify_smoke_outputs.py \
      --output-dir /workspace/outputs \
      --expected-device cuda \
      --expected-model mobilenet_v3_large \
      --expected-min-trials 3 \
      --expected-experiments exp_a_batch_scaling,exp_d_backend_comparison \
      --require-build-metadata \
      --summary-out /workspace/outputs/gpu_smoke_summary.json

  touch "${ABS_OUTPUT}/.host_write_ok" && rm -f "${ABS_OUTPUT}/.host_write_ok"

  echo ""
  echo "NVIDIA GPU Docker smoke test completed and verified successfully."
  echo "  Output directory : ${ABS_OUTPUT}"
  echo "  Environment JSON : ${ABS_OUTPUT}/environment.json"
  echo "  Markdown Report  : ${ABS_OUTPUT}/report.md"
  echo "  Verification JSON: ${ABS_OUTPUT}/gpu_smoke_summary.json"
  exit 0
fi
