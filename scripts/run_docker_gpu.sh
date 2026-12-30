#!/usr/bin/env bash
# Reproducible Linux GPU Docker runner for vision-inference-benchmark (Phase 3).
# Mounts all historical result suites strictly read-only (:ro) and writes new outputs
# into an isolated target directory.

set -euo pipefail

IMAGE_TAG="${IMAGE_TAG:-vision-bench:cuda}"
CONFIG_PATH="configs/linux_docker_validation.yaml"
OUTPUT_DIR="results/linux_docker_validation"
DATA_DIR="data"
CACHE_DIR="cache"
BUILD_IMAGE=0
VERIFY_ONLY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/run_docker_gpu.sh [OPTIONS]

Options:
  --image TAG          Docker image tag (default: vision-bench:cuda)
  --config PATH        YAML config inside repository (default: configs/linux_docker_validation.yaml)
  --output-dir DIR     Isolated host output directory (default: results/linux_docker_validation)
  --data-dir DIR       Host dataset cache directory (default: data)
  --cache-dir DIR      Host model/torch cache directory (default: cache)
  --build              Build docker/Dockerfile.cuda before executing
  --verify-only        Only verify GPU doctor + read-only historical provenance inside container
  --dry-run            Print exact Docker commands without executing them
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE_TAG="$2"; shift 2 ;;
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --build) BUILD_IMAGE=1; shift ;;
    --verify-only) VERIFY_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN] %q' "$1"
    shift
    for arg in "$@"; do
      printf ' %q' "$arg"
    done
    printf '\n'
  else
    "$@"
  fi
}

if [[ "$BUILD_IMAGE" -eq 1 ]]; then
  run_cmd docker build -f "$REPO_ROOT/docker/Dockerfile.cuda" -t "$IMAGE_TAG" "$REPO_ROOT"
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$REPO_ROOT/$OUTPUT_DIR" "$REPO_ROOT/$DATA_DIR" "$REPO_ROOT/$CACHE_DIR"
fi

HOST_GIT_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
HOST_GIT_BRANCH="$(git -C "$REPO_ROOT" symbolic-ref --short HEAD 2>/dev/null || true)"
if [[ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]]; then
  HOST_GIT_DIRTY="true"
else
  HOST_GIT_DIRTY="false"
fi

DOCKER_COMMON=(
  docker run --rm --gpus all
  --ipc=host
  -e NVIDIA_VISIBLE_DEVICES=all
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility
  -e "VISION_BENCH_GIT_COMMIT=$HOST_GIT_COMMIT"
  -e "VISION_BENCH_GIT_BRANCH=$HOST_GIT_BRANCH"
  -e "VISION_BENCH_GIT_DIRTY=$HOST_GIT_DIRTY"
  -v "$REPO_ROOT/results/full_gpu:/workspace/results/full_gpu:ro"
  -v "$REPO_ROOT/results/baseline_stability:/workspace/results/baseline_stability:ro"
  -v "$REPO_ROOT/results/baseline_stability_g6:/workspace/results/baseline_stability_g6:ro"
  -v "$REPO_ROOT/$OUTPUT_DIR:/workspace/$OUTPUT_DIR"
  -v "$REPO_ROOT/$DATA_DIR:/workspace/data"
  -v "$REPO_ROOT/$CACHE_DIR:/workspace/cache"
)

# 1. Verify Linux GPU environment & read-only cross-platform provenance of historical Windows results
run_cmd "${DOCKER_COMMON[@]}" "$IMAGE_TAG" doctor
run_cmd "${DOCKER_COMMON[@]}" "$IMAGE_TAG" provenance --input /workspace/results/full_gpu
run_cmd "${DOCKER_COMMON[@]}" "$IMAGE_TAG" provenance --input /workspace/results/baseline_stability
run_cmd "${DOCKER_COMMON[@]}" "$IMAGE_TAG" provenance --input /workspace/results/baseline_stability_g6

if [[ "$VERIFY_ONLY" -eq 1 ]]; then
  exit 0
fi

# 2. Run isolated Linux Docker & native Triton torch.compile benchmark (Experiment H)
run_cmd "${DOCKER_COMMON[@]}" "$IMAGE_TAG" run --config "/workspace/$CONFIG_PATH" --only exp_h --output-dir "/workspace/$OUTPUT_DIR" --data-dir /workspace/data
run_cmd "${DOCKER_COMMON[@]}" "$IMAGE_TAG" provenance --input "/workspace/$OUTPUT_DIR"
