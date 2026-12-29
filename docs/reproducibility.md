# Reproducibility & Provenance Guide

Every table, claim, and figure in this repository is generated directly from immutable per-run provenance records and raw JSON/CSV artifacts stored under `results/`.

## 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# Install CUDA PyTorch (adjust index URL for your CUDA runtime)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install benchmark package + ONNX Runtime GPU + dev tools
pip install -e ".[dev,onnx-gpu]"
```

For CPU-only environments:

```bash
pip install -e ".[dev,onnx]"
```

## 2. Verify Hardware & Runtime Stack

```bash
vision-bench doctor --json-out results/full_gpu/environment.json
```

Confirm:
- `CUDA Available: True` (for GPU suites)
- `ORT Providers` contains `CUDAExecutionProvider` (for GPU ONNX Runtime runs)
- `pytest -q` passes all unit, provenance, parity, adaptive precision, and workload tests

## 3. Per-Run Provenance & Incremental Suite Manifest

Each experiment execution creates an isolated run directory under `<output_dir>/runs/<run_id>/` containing:
- `provenance.json`: Run ID, experiment name, UTC start/finish timestamps, exact 40-char Git commit SHA and working-tree dirty flag, seed, model/weight metadata, dataset fingerprint, hardware/software snapshot, TF32 state, resolved configuration, execution status (`running` / `completed` / `failed`), and SHA-256 checksums for every produced artifact.
- `config_resolved.json` and `environment.json` snapshots isolated to that specific run.

Updating one experiment refreshes its pointer in `<output_dir>/suite_manifest.json` without overwriting metadata from sibling experiments. Legacy v0.1.0 artifacts migrated into `suite_manifest.json` are explicitly tagged `provenance_origin: "legacy_migrated"` with unverified historical fields marked `legacy_unknown` rather than fabricated.

Audit any results directory at any time:

```bash
vision-bench provenance --input results/full_gpu
```

The provenance validator flags missing artifacts, SHA-256 mismatches, failed/interrupted runs, stale timestamps, incompatible devices, and legacy-origin records, and surfaces the audit table directly inside `report.md`.

## 4. Fast CPU Smoke Test (~1 minute on CPU)

```bash
vision-bench run --config configs/quickstart.yaml
vision-bench report --input results/quickstart
```

## 5. Full GPU Benchmark Suite

```bash
# Optional: keep PyTorch weight cache inside the repository workspace
# PowerShell: $env:TORCH_HOME = "$PWD\cache\torch"; $env:PYTHONUTF8 = "1"
# Bash:       export TORCH_HOME="$PWD/cache/torch" PYTHONUTF8=1

# Download & cache Imagenette2-320 validation set (~95 MB)
vision-bench data --dataset imagenette --data-dir data

# Experiments A (Batch Scaling), B (Precision Reliability), D (Backends)
vision-bench run --config configs/full_gpu.yaml

# Experiment C (Region-Level Batched Inference)
vision-bench regions --config configs/regions.yaml

# Experiment E (torch.profiler Snapshot + 2x2 Controlled Parity/Latency Ablation)
vision-bench profile --config configs/profiling.yaml

# Experiment F (Confidence-Aware Adaptive Precision Calibration & Real Online Timing)
vision-bench adaptive --config configs/adaptive.yaml

# Experiment F2 (Shared-Image + Batched Focal-Crop ViT-B/16 on 50 COCO 2017 Scenes)
vision-bench workload --config configs/region_workload.yaml

# Verify provenance integrity across all experiments
vision-bench provenance --input results/full_gpu

# Regenerate Markdown report and all SVG + 300-DPI PNG figures
vision-bench report --input results/full_gpu --figures-dir assets
```

## 6. Regenerating Figures Without Re-Running Benchmarks

Because all raw trial measurements, confidence intervals, calibration records, and flip traces are persisted under `results/full_gpu/`, every figure and `report.md` can be regenerated offline:

```bash
vision-bench report --input results/full_gpu --figures-dir assets
```
