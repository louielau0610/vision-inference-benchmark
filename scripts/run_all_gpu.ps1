$ErrorActionPreference = "Stop"

Write-Output "=== 1. Environment Diagnostics ==="
vision-bench doctor --json-out results/full_gpu/environment.json

Write-Output "=== 2. Prepare Real Public Datasets (Imagenette2-320) ==="
vision-bench data --dataset imagenette --data-dir data

Write-Output "=== 3. Run Full GPU Suite (Experiments A, B, D) ==="
vision-bench run --config configs/full_gpu.yaml

Write-Output "=== 4. Run Region-Level Batched Inference (Experiment C) ==="
vision-bench regions --config configs/regions.yaml

Write-Output "=== 5. Run Profiling & Measured Optimization Study (Experiment E) ==="
vision-bench profile --config configs/profiling.yaml

Write-Output "=== 6. Generate Publication Figures & Markdown Report ==="
vision-bench report --input results/full_gpu --figures-dir assets
