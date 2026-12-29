#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Environment Diagnostics ==="
vision-bench doctor --json-out results/full_gpu/environment.json

echo "=== 2. Prepare Real Public Datasets (Imagenette2-320) ==="
vision-bench data --dataset imagenette --data-dir data

echo "=== 3. Run Full GPU Suite (Experiments A, B, D) ==="
vision-bench run --config configs/full_gpu.yaml

echo "=== 4. Run Region-Level Batched Inference (Experiment C) ==="
vision-bench regions --config configs/regions.yaml

echo "=== 5. Run Profiling & Measured Optimization Study (Experiment E) ==="
vision-bench profile --config configs/profiling.yaml

echo "=== 6. Generate Publication Figures & Markdown Report ==="
vision-bench report --input results/full_gpu --figures-dir assets
