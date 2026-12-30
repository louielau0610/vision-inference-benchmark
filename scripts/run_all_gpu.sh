#!/usr/bin/env bash
# Full GPU benchmark suite orchestrator (Experiments A-F2) with fail-fast,
# dry-run, step selection, and output directory overrides.
set -euo pipefail

DRY_RUN=0
OUTPUT_DIR="results/full_gpu"
FIGURES_DIR=""
DATA_DIR="data"
ONLY_STEPS=""
ALL_STEPS=(doctor data abd c e f f2 provenance report)

usage() {
  cat <<'EOF'
Usage: scripts/run_all_gpu.sh [OPTIONS]

Options:
  --dry-run                Print planned commands without executing them.
  --only <steps>           Comma-separated subset of steps to run.
                           Valid steps: doctor,data,abd,c,e,f,f2,provenance,report
  --output-dir <dir>       Override benchmark output directory (default: results/full_gpu).
  --figures-dir <dir>      Override report figures directory (default: assets when
                           output-dir is results/full_gpu, else <output-dir>/figures).
  --data-dir <dir>         Dataset cache directory (default: data).
  -h, --help               Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --only)
      [[ $# -ge 2 ]] || { echo "ERROR: --only requires an argument." >&2; exit 2; }
      ONLY_STEPS="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --output-dir requires an argument." >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --figures-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --figures-dir requires an argument." >&2; exit 2; }
      FIGURES_DIR="$2"
      shift 2
      ;;
    --data-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --data-dir requires an argument." >&2; exit 2; }
      DATA_DIR="$2"
      shift 2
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

if [[ -z "$FIGURES_DIR" ]]; then
  if [[ "$OUTPUT_DIR" == "results/full_gpu" ]]; then
    FIGURES_DIR="assets"
  else
    FIGURES_DIR="${OUTPUT_DIR}/figures"
  fi
fi

SELECTED_STEPS=()
if [[ -z "$ONLY_STEPS" ]]; then
  SELECTED_STEPS=("${ALL_STEPS[@]}")
else
  IFS=',' read -r -a RAW_STEPS <<< "$ONLY_STEPS"
  for step in "${RAW_STEPS[@]}"; do
    step="${step// /}"
    [[ -n "$step" ]] || continue
    valid=0
    for allowed in "${ALL_STEPS[@]}"; do
      if [[ "$step" == "$allowed" ]]; then
        valid=1
        break
      fi
    done
    if [[ "$valid" -ne 1 ]]; then
      echo "ERROR: Unknown step '$step'. Valid steps: ${ALL_STEPS[*]}" >&2
      exit 2
    fi
    SELECTED_STEPS+=("$step")
  done
fi

should_run() {
  local target="$1"
  for s in "${SELECTED_STEPS[@]}"; do
    if [[ "$s" == "$target" ]]; then
      return 0
    fi
  done
  return 1
}

run_cmd() {
  local label="$1"
  shift
  echo "=== ${label} ==="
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

export PYTHONUTF8=1

if should_run "doctor"; then
  run_cmd "1. Environment Diagnostics" \
    vision-bench doctor --json-out "${OUTPUT_DIR}/environment.json"
fi

if should_run "data"; then
  run_cmd "2a. Prepare Imagenette2-320 Validation Set" \
    vision-bench data --dataset imagenette --data-dir "${DATA_DIR}"
  run_cmd "2b. Prepare COCO 2017 Multi-Region Validation Subset (min_boxes=4, 50 images)" \
    vision-bench data --dataset coco_regions --data-dir "${DATA_DIR}" --max-images 50 --min-boxes 4
  run_cmd "2c. Prepare COCO 2017 Dense Subset for Experiment C (min_boxes=8, 16 images)" \
    vision-bench data --dataset coco_regions --data-dir "${DATA_DIR}" --max-images 16 --min-boxes 8
fi

if should_run "abd"; then
  run_cmd "3. Run Experiments A, B, and D (Scaling, Precision Reliability, Backends)" \
    vision-bench run --config configs/full_gpu.yaml --output-dir "${OUTPUT_DIR}" --data-dir "${DATA_DIR}"
fi

if should_run "c"; then
  run_cmd "4. Run Experiment C (Region-Level Batched Inference)" \
    vision-bench regions --config configs/regions.yaml --output-dir "${OUTPUT_DIR}" --data-dir "${DATA_DIR}"
fi

if should_run "e"; then
  run_cmd "5. Run Experiment E (Profiling & 2x2 Controlled Ablation)" \
    vision-bench profile --config configs/profiling.yaml --output-dir "${OUTPUT_DIR}" --data-dir "${DATA_DIR}"
fi

if should_run "f"; then
  run_cmd "6. Run Experiment F (Confidence-Aware Adaptive Precision Inference)" \
    vision-bench adaptive --config configs/adaptive.yaml --output-dir "${OUTPUT_DIR}" --data-dir "${DATA_DIR}"
fi

if should_run "f2"; then
  run_cmd "7. Run Experiment F2 (Shared-Image + Batched Focal-Crop Region Workload)" \
    vision-bench workload --config configs/region_workload.yaml --output-dir "${OUTPUT_DIR}" --data-dir "${DATA_DIR}"
fi

if should_run "provenance"; then
  run_cmd "8. Validate Artifact Integrity & Provenance" \
    vision-bench provenance --input "${OUTPUT_DIR}"
fi

if should_run "report"; then
  run_cmd "9. Generate Publication Figures & Markdown Report" \
    vision-bench report --input "${OUTPUT_DIR}" --figures-dir "${FIGURES_DIR}"
fi
