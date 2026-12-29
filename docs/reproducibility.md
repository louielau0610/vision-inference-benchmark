# Reproducibility Guide

Every table and figure in this repository is generated directly from raw JSON and CSV records stored under `results/`.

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
- `pytest -q` passes all unit, parity, and fallback-guard tests

## 3. Fast CPU/GPU Smoke Test (~1 minute on CPU)

```bash
vision-bench run --config configs/quickstart.yaml
vision-bench report --input results/quickstart
```

## 4. Full GPU Benchmark Suite

```bash
# Download & cache Imagenette2-320 validation set (~95 MB)
vision-bench data --dataset imagenette --data-dir data

# Run Experiments A (Batch Scaling), B (Precision Reliability), D (Backends)
vision-bench run --config configs/full_gpu.yaml

# Run Experiment C (Region-Level Batched Inference)
vision-bench regions --config configs/regions.yaml

# Run Experiment E (torch.profiler + Optimization A/B Study)
vision-bench profile --config configs/profiling.yaml

# Regenerate Markdown report and all SVG + 300-DPI PNG figures
vision-bench report --input results/full_gpu --figures-dir assets
```

## 5. Regenerating Figures Without Re-Running Benchmarks

Because all raw trial measurements, confidence intervals, and binned flip counts are persisted in `results/full_gpu/*.json`, you can regenerate every figure offline at any time:

```bash
vision-bench report --input results/full_gpu --figures-dir assets
```
