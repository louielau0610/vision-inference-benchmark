# Vision Inference Benchmark

A reproducible machine learning systems benchmark answering a concrete engineering question:

> **How do batching, numerical precision, region-level scheduling, and inference backends affect the throughput, latency, memory footprint, and prediction reliability of vision models?**

All results, tables, and figures in this repository are generated directly from raw experimental artifacts (`results/full_gpu/*.json`, `*.csv`) collected on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB, Ada Lovelace SM 8.9)** with an **Intel Core i7-14700HX**, using official `torchvision` pretrained weights and public datasets (**Imagenette2-320** validation set and a **COCO 2017** validation multi-object subset).

---

## Key Findings

1. **Batch-size saturation depends sharply on architecture and precision (Experiment A).**
   - **ViT-B/16 (FP32)** saturates at **batch size 4** (`117.6 img/s`); increasing to `B=128` adds no throughput (`115.6 img/s`) while inflating batch latency **32.5×** (`34.1 -> 1,108.6 ms`) and VRAM **3.7×** (`371 -> 1,375 MiB`). Enabling **FP16/BF16 AMP** lifts peak throughput **2.9×** (`343.9–351.3 img/s`) and shifts saturation to `B=16–32`.
   - **ResNet-50** scales to `398.3 img/s` (`7.17×` vs. `B=1`) at `B=64` in FP32 and **`976.0 img/s`** (`B=32`, BF16 AMP) / **`885.9 img/s`** (`B=128`, FP16 AMP) while cutting `B=128` VRAM by **43.8%** (`1,453.9 -> 816.9 MiB`).
   - **MobileNetV3-Large** is kernel-launch bound at small batches: batch latency remains nearly flat (`18–20 ms`) from `B=1` to `B=64` under FP16 AMP, producing a **64.2× speedup** (`54.5 -> 3,495.0 img/s`, `0.29 ms/img` amortized) before regressing at `B=128` (`3,110.3 img/s`).

2. **100% of reduced-precision Top-1 prediction flips occur below an FP32 confidence margin of 0.1, and FP16 is dramatically more faithful than BF16 (Experiment B, n = 3,925 real Imagenette images).**
   - Across **58,875 paired evaluations** (3 models × 5 reduced-precision modes × 3,925 validation images), **169 / 169 Top-1 flips occurred exclusively in the `[0.0, 0.1)` FP32 margin bin** (`P_top1 − P_top2 < 0.1`), with **0 / 52,665 flips** whenever `margin >= 0.1`.
   - Because FP16 retains 10 mantissa bits vs. BF16's 7 mantissa bits, **BF16 flips 4.7×–15× more predictions than FP16** on the same images: on MobileNetV3-Large inside `[0.0, 0.1)`, `BF16 Cast` flips **10.87%** (`59/543`, `Logit MAE = 0.0392`, `Max Abs Err = 3.20`) whereas `FP16 Cast` flips only **0.74%** (`4/543`, `Logit MAE = 0.0049`).
   - Aggregate Top-1 accuracy masks sample churn: MobileNetV3-Large `BF16 Cast` changed 59 predictions yet stayed within `+0.15%` Top-1 accuracy (`80.56%` vs. `80.41%`, McNemar exact test non-significant), showing why regression testing requires paired agreement and KL metrics.

3. **Cross-image region batching unlocks 2.53×–3.05× speedups on real COCO scenes with 100.00% prediction parity, while exposing a CPU preprocessing bottleneck (Experiment C).**
   - At 1 region/image (8 images), `per_image` cannot batch across images (`41.9 reg/s` ResNet-50), whereas `cross_image` and `dynamic_microbatch` pack across images for **2.41×–2.53×** end-to-end speedup (`114.8–120.5 reg/s`). At 64 regions/image (512 crops), batching reaches **3.05×** on ResNet-50 and **1.59×** on ViT-B/16 with **0 missing predictions, 100.00% exact `(image_id, region_id)` ordering, and 100.00% Top-1 agreement** (`max logit diff <= 2.0e-5`).

4. **Backend wins are batch-size and architecture dependent—including real compiler regressions (Experiment D).**
   - At `B=1` (`FP16 Cast`), **ONNX Runtime CUDA** speeds up ResNet-50 by **2.75×** (`18.61 -> 6.93 ms`) and MobileNetV3-Large by **2.95×** (`19.81 -> 6.78 ms`).
   - At `B=32` (`FP16 Cast`), **`torch.compile` (Inductor + Triton 3.9)** achieves **1.32×** on ResNet-50 (`801.0 img/s`) and **1.65×** on MobileNetV3-Large (`3,171.4 img/s`), at a one-time JIT cost of `38.1–69.3 s`.
   - **Honest negative result**: On `ViT-B/16` at `B=8, 32`, `torch.compile` **regresses (`0.42×–0.82×`)** on this 24-SM GPU where Inductor disables `max_autotune_gemm`. Meanwhile, legacy TorchScript ONNX opset 17 export fails on `aten::_native_multi_head_attention` and is logged explicitly as unsupported without silent fallback.

5. **Profiling-driven GPU preprocessing + NHWC cuts end-to-end multi-region latency by 61.7% (2.61× speedup), with a quantified resampler parity trade-off (Experiment E).**
   - `torch.profiler` revealed that PIL CPU crop/resize and blocking H2D transfers consumed **61.7%** (`749.8 ms`) of end-to-end latency (`1,215.1 ms`) for 256 ResNet-50 FP16 AMP crops.
   - Uploading parent images once via pinned memory + GPU `F.interpolate` crop/resize cut preprocessing **12.4×** (`749.8 -> 60.5 ms`, **2.39×** overall); adding `torch.channels_last` (NHWC) switched cuDNN to optimized Tensor Core NHWC kernels (`289.3 -> 240.5 ms`), reaching **2.61× end-to-end speedup** (`465.3 ms`, paired bootstrap 95% CI: `[-800.9, -700.1] ms`).
   - **Trade-offs**: Peak GPU VRAM increased by `+33.6 MiB` (`388.6 -> 422.2 MiB`), and switching from PIL bilinear to PyTorch GPU `F.interpolate` changed `11/256` Top-1 labels (`95.70%` agreement, `mean logit diff = 0.0312`), whereas `channels_last` added zero further flips.

---

## Main Benchmark Figures

![Throughput vs Batch Size](assets/fig1_throughput_vs_batch_size.png)

![Prediction Flip Rate vs FP32 Confidence Margin](assets/fig7_flip_rate_vs_margin.png)

---

## System Architecture

![Vision Inference Benchmark System Architecture](assets/system_architecture.png)

---

## Quick Start

### Installation

```bash
# Clone and enter repository
cd vision-inference-benchmark

# Create virtual environment
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate

# Install CUDA PyTorch (optional: omit --index-url for CPU-only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install package with dev tools and ONNX Runtime (use .[dev,onnx] on CPU)
pip install -e ".[dev,onnx-gpu]"
```

> **CUDA ABI Note**: Ensure `onnxruntime-gpu` matches your PyTorch CUDA major version (e.g., `onnxruntime-gpu==1.23.2` for CUDA 12.x). If a mismatch occurs, `vision-bench` raises `SilentFallbackError` rather than silently running on CPU.

### Core CLI Workflow

```bash
# 1. Inspect hardware, CUDA/cuDNN, TF32 flags, ORT providers, and TensorRT
vision-bench doctor

# 2. Fast CPU/GPU smoke test (~1 min on CPU, no external dataset downloads)
vision-bench run --config configs/quickstart.yaml
vision-bench report --input results/quickstart

# 3. Prepare real public datasets (Imagenette2-320 + COCO 2017 val subset)
vision-bench data --dataset all --data-dir data

# 4. Run full GPU benchmark suite (Experiments A, B, D, C, E)
vision-bench run --config configs/full_gpu.yaml
vision-bench regions --config configs/regions.yaml
vision-bench profile --config configs/profiling.yaml

# 5. Regenerate Markdown report and publication SVG + 300-DPI PNG figures
vision-bench report --input results/full_gpu --figures-dir assets

# 6. Run unit, parity, and fallback-guard tests
pytest -q
```

---

## Benchmark Methodology

Detailed experimental protocols are documented in [docs/methodology.md](docs/methodology.md). Key rigor guarantees:

- **Fixed Seeds & Strict Evaluation**: Python, NumPy, and PyTorch/CUDA RNGs fixed (`seed=42`); all models evaluated strictly under `model.eval()`, `requires_grad_(False)`, and `torch.inference_mode()`.
- **Explicit Reference Precision**: Strict IEEE FP32 disables both `cuda.matmul.allow_tf32` and `cudnn.allow_tf32` (`float32_matmul_precision="highest"`). TF32 is benchmarked independently as `fp32_tf32`.
- **Precision Mode Separation**: Explicitly distinguishes full FP32, TF32, Automatic Mixed Precision (`fp16_amp`, `bf16_amp`), explicit weight casting (`fp16_cast`, `bf16_cast`), and dynamic INT8 quantization (`int8_dynamic`, CPU).
- **Synchronized GPU Timing & Thermal Mitigation**: Warmup iterations precede CUDA Event timing (`torch.cuda.Event` + `torch.cuda.synchronize`). Independent trials (`K=5` or `K=10`) are executed in **randomized interleaved order** across configurations to counter thermal throttling and boost-clock drift; adjacent inner-loop iterations are never treated as independent trials.
- **Statistical Inference**: Reports Mean, Median, Std, P95, P99 (with automatic sample-size warnings when `n < 20` or `n < 100`), reproducible **2,000-resample percentile bootstrap 95% CIs**, **exact two-sided McNemar tests** on paired classification outcomes, and **Wilson score 95% CIs** on binned flip rates.
- **Data Provenance**: Synthetic Gaussian tensors are explicitly tagged `is_real_data=False`, `task_accuracy_valid=False` and cannot emit task accuracy numbers. Real accuracy uses the verified 10-class Imagenette -> ImageNet-1K mapping validated programmatically against `weights.meta["categories"]`.
- **No Silent Fallback**: ONNX Runtime verifies `CUDAExecutionProvider` in `session.get_providers()` after session creation and raises `SilentFallbackError` if CPU fallback occurs.

---

## Experimental Results

All measurements below were captured on **Windows 11**, **Intel Core i7-14700HX (20C/28T)**, **NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB, SM 8.9, Driver 617.14)**, **PyTorch 2.14.1+cu126**, **torchvision 0.29.1+cu126**, **ONNX Runtime 1.23.2**, **Triton 3.9.0**.

### Experiment A — Batch Size Scaling & Saturation

Selected operating points from [exp_a_batch_scaling.csv](results/full_gpu/exp_a_batch_scaling.csv) (5 randomized independent trials × 30 timed CUDA-Event iterations per point):

| Model | Precision | B=1 Throughput (img/s) | Peak Throughput (img/s) | Peak Batch | Speedup vs B=1 | Amortized at Peak (ms/img) | Peak VRAM at B=128 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | FP32 (No TF32) | 55.6 | 398.3 | 64 | 7.17× | 2.51 | 1,453.9 |
| ResNet-50 | FP16 AMP | 40.2 | 885.9 | 128 | 22.04× | 1.13 | 816.9 |
| ResNet-50 | BF16 AMP | 53.6 | 976.0 | 32 | 18.21× | 1.04 | 816.9 |
| ViT-B/16 | FP32 (No TF32) | 77.3 | 121.2 | 64 (sat @ 4) | 1.57× | 8.26 | 1,375.0 |
| ViT-B/16 | FP16 AMP | 61.8 | 343.9 | 128 | 5.57× | 2.91 | 1,078.7 |
| ViT-B/16 | BF16 AMP | 62.4 | 351.3 | 64 | 5.63× | 2.85 | 1,078.7 |
| MobileNetV3-L | FP32 (No TF32) | 69.2 | 1,852.8 | 32 | 26.78× | 0.54 | 985.3 |
| MobileNetV3-L | FP16 AMP | 54.5 | 3,495.0 | 64 | 64.16× | 0.29 | 545.3 |
| MobileNetV3-L | BF16 AMP | 49.6 | 2,840.3 | 64 | 57.31× | 0.35 | 545.3 |

| Batch Latency & Amortized Cost | Peak Memory Footprint |
|---|---|
| ![Latency vs Batch Size](assets/fig2_latency_vs_batch_size.png) | ![Memory vs Batch Size](assets/fig3_memory_vs_batch_size.png) |

![Throughput-Latency Pareto Frontier](assets/fig8_pareto_frontier.png)

### Experiment D — Inference Backend Comparison

Comparing **PyTorch Eager**, **ONNX Runtime CUDA (`CUDAExecutionProvider` + GPU IO-Binding)**, **`torch.compile` (TorchInductor + Triton)**, and **TensorRT** on identical weights and synthetic tensors ([exp_d_backend_comparison.csv](results/full_gpu/exp_d_backend_comparison.csv)):

| Model | Precision | Backend | Export/Compile (ms) | B=1 Lat (ms) | B=1 Speedup | B=8 Speedup | B=32 Throughput (img/s) | B=32 Speedup | Logit MAE (B=32) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 | FP32 | PyTorch Eager | 0.0 | 11.80 | 1.00× | 1.00× | 270.6 | 1.00× | 0.00000 |
| ResNet-50 | FP32 | ONNX Runtime CUDA | 2,750.6 | 6.40 | **1.85×** | 1.25× | 322.0 | 1.19× | 0.00076 |
| ResNet-50 | FP32 | torch.compile (Inductor) | 88,272.8 | 10.24 | 1.15× | 1.13× | 334.9 | **1.24×** | 0.00000 |
| ResNet-50 | FP16 Cast | PyTorch Eager | 0.0 | 18.61 | 1.00× | 1.00× | 607.5 | 1.00× | 0.00120 |
| ResNet-50 | FP16 Cast | ONNX Runtime CUDA | 3,236.5 | 6.93 | 2.75× | 1.08× | 579.4 | 0.95× | 0.00259 |
| ResNet-50 | FP16 Cast | torch.compile (Inductor) | 38,144.5 | 6.36 | **2.93×** | **1.51×** | 801.0 | **1.32×** | 0.00120 |
| ViT-B/16 | FP16 Cast | PyTorch Eager | 0.0 | 12.20 | 1.00× | 1.00× | 303.7 | 1.00× | 0.00045 |
| ViT-B/16 | FP16 Cast | ONNX Runtime CUDA | — | — | — | — | — | — | *Unsupported (`aten::_native_multi_head_attention`, opset 17)* |
| ViT-B/16 | FP16 Cast | torch.compile (Inductor) | 22,497.9 | 7.16 | **1.71×** | 0.63× | 247.7 | 0.82× | 0.00038 |
| MobileNetV3-L | FP16 Cast | PyTorch Eager | 0.0 | 19.81 | 1.00× | 1.00× | 1,927.7 | 1.00× | 0.00724 |
| MobileNetV3-L | FP16 Cast | ONNX Runtime CUDA | 1,832.7 | 6.78 | **2.95×** | **2.81×** | 2,149.3 | 1.11× | 0.01016 |
| MobileNetV3-L | FP16 Cast | torch.compile (Inductor) | 69,302.1 | 8.32 | 2.40× | 2.59× | 3,171.4 | **1.65×** | 0.00768 |

*TensorRT was cleanly marked `status=unsupported` (`tensorrt Python package not installed`) across all configurations.*

![Backend Speedup Comparison](assets/fig5_backend_speedup.png)

---

## Numerical Reliability Analysis (Experiment B)

Paired evaluation across all **3,925 validation images** of **Imagenette2-320** (`batch_size=32`, final incomplete batch `21` preserved via `drop_last=False`) mapped to official ImageNet-1K indices ([exp_b_precision_reliability.csv](results/full_gpu/exp_b_precision_reliability.csv)):

| Model | Precision | TF32 | Top-1 Acc (%) | Top-5 Acc (%) | Top-1 Agreement (%) | Flips (/3,925) | Flip Rate in `[0.0, 0.1)` | Logit MAE | Max Abs Err | KL Divergence |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 | FP32 (Ref) | False | 87.18 | 98.90 | 100.00 | 0 | 0.00% | 0.00000 | 0.0000 | 0.000000 |
| ResNet-50 | FP32 (TF32) | True | 87.16 | 98.90 | 99.92 | 3 | 0.56% (3/537) | 0.00086 | 0.0704 | 2.43e-6 |
| ResNet-50 | FP16 AMP | False | 87.16 | 98.90 | 99.92 | 3 | 0.56% (3/537) | 0.00114 | 0.1793 | 4.24e-6 |
| ResNet-50 | BF16 AMP | False | 87.18 | 98.90 | 99.64 | 14 | 2.61% (14/537) | 0.00805 | 0.6637 | 2.29e-4 |
| ResNet-50 | FP16 Cast | False | 87.21 | 98.90 | 99.92 | 3 | 0.56% (3/537) | 0.00138 | 0.2135 | 6.33e-6 |
| ResNet-50 | BF16 Cast | False | 87.18 | 98.90 | 99.59 | 16 | 2.98% (16/537) | 0.01006 | 0.8708 | 3.65e-4 |
| ViT-B/16 | FP32 (Ref) | False | 91.41 | 99.44 | 100.00 | 0 | 0.00% | 0.00000 | 0.0000 | 0.000000 |
| ViT-B/16 | FP32 (TF32) | True | 91.41 | 99.44 | 100.00 | 0 | 0.00% (0/162) | 0.00068 | 0.1228 | 4.96e-7 |
| ViT-B/16 | FP16 AMP | False | 91.44 | 99.44 | 99.97 | 1 | 0.62% (1/162) | 0.00076 | 0.1283 | 9.53e-7 |
| ViT-B/16 | BF16 AMP | False | 91.52 | 99.44 | 99.90 | 4 | 2.47% (4/162) | 0.00567 | 0.6507 | 5.67e-5 |
| ViT-B/16 | FP16 Cast | False | 91.41 | 99.44 | 100.00 | 0 | 0.00% (0/162) | 0.00087 | 0.1190 | 1.12e-6 |
| ViT-B/16 | BF16 Cast | False | 91.52 | 99.44 | 99.85 | 6 | 3.70% (6/162) | 0.00660 | 0.6576 | 6.62e-5 |
| MobileNetV3-L | FP32 (Ref) | False | 80.41 | 96.99 | 100.00 | 0 | 0.00% | 0.00000 | 0.0000 | 0.000000 |
| MobileNetV3-L | FP32 (TF32) | True | 80.36 | 96.99 | 99.95 | 2 | 0.37% (2/543) | 0.00155 | 0.0388 | 3.68e-6 |
| MobileNetV3-L | FP16 AMP | False | 80.38 | 96.99 | 99.87 | 5 | 0.92% (5/543) | 0.00317 | 0.1476 | 1.45e-5 |
| MobileNetV3-L | BF16 AMP | False | 80.46 | 96.92 | 98.75 | 49 | **9.02%** (49/543) | 0.02671 | 1.6150 | 1.01e-3 |
| MobileNetV3-L | FP16 Cast | False | 80.33 | 96.97 | 99.90 | 4 | 0.74% (4/543) | 0.00485 | 0.1389 | 3.39e-5 |
| MobileNetV3-L | BF16 Cast | False | 80.56 | 96.79 | 98.50 | 59 | **10.87%** (59/543) | 0.03917 | 3.1964 | 2.13e-3 |

Every bin with FP32 confidence margin `>= 0.1` recorded **0 flips** across all models and precisions. This empirically motivates **confidence-gated fallback**: serve low-precision inference by default and selectively re-run FP32 only when the top-2 probability margin falls below `0.1`.

![Precision vs Prediction Reliability](assets/fig4_precision_vs_agreement.png)

---

## Region-Level Batched Inference (Experiment C)

`vision_bench.batching` is designed as a standalone production-ready module for multi-region image workloads (e.g., object crop classification, region-level VLM encoders). It supports four scheduling policies—`sequential`, `per_image`, `cross_image`, and `dynamic_microbatch`—with adaptive OOM micro-batch halving and strict `(image_id, region_id, original_index)` order restoration.

### Standalone Usage

```python
import torch
from PIL import Image
from vision_bench.models import load_model
from vision_bench.batching import ImageRegions, RegionBox, RegionBatchEngine, verify_region_parity

loaded = load_model("resnet50", pretrained=True, device="cuda")
engine = RegionBatchEngine(loaded, device=torch.device("cuda"), max_batch_size=32)

workload = [
    ImageRegions(
        image_id="scene_01",
        image=Image.open("scene_01.jpg"),
        regions=[
            RegionBox("obj_0", 12, 30, 180, 210),
            RegionBox("obj_1", 200, 45, 420, 310),
        ],
    )
]

ref = engine.run(workload, strategy="sequential")
batched = engine.run(workload, strategy="dynamic_microbatch")
audit = verify_region_parity(ref, batched)
assert audit.missing_predictions == 0 and audit.ordering_exact and audit.top1_agreement == 1.0
```

### Edge Cases Verified by Unit Tests (`tests/test_region_batching.py`)

- Empty region lists (single image or entire batch)
- Non-finite (`NaN`/`Inf`), inverted (`x2 <= x1`), and zero-area boxes (cleanly rejected with reason)
- Partially out-of-bounds boxes (clamped to `[0, W] × [0, H]`) vs. completely out-of-bounds boxes (rejected)
- Heterogeneous image dimensions within the same cross-image batch
- Exact duplicate bounding boxes (preserved 1-to-1 without dropping requests)
- Non-divisible total region counts (clean remainder micro-batch)
- Input order permutations (output order strictly invariant to batching strategy)
- CUDA Out-of-Memory recovery (automatic recursive micro-batch halving down to `B=1` with zero dropped regions)

### Measured COCO 2017 Multi-Region Scaling (8 Images × 1..64 Regions/Image, FP32)

All 48 model × density × strategy configurations achieved **0 missing predictions, `ordering_exact=True`, `id_mapping_exact=True`, and 100.00% Top-1 agreement** ([exp_c_region_batching.csv](results/full_gpu/exp_c_region_batching.csv)).

| Model | Regions/Img (Total) | Sequential (reg/s) | Per-Image (reg/s) | Cross-Image (reg/s) | Dynamic Micro-Batch (reg/s) | Best Speedup |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 1 (8) | 47.5 | 41.9 | 114.8 | **120.5** | **2.53×** |
| ResNet-50 | 16 (128) | 48.5 | **149.3** | 137.8 | 134.3 | **3.08×** |
| ResNet-50 | 64 (512) | 45.5 | 137.7 | **138.8** | 134.9 | **3.05×** |
| ViT-B/16 | 1 (8) | 44.9 | 44.7 | 72.6 | **73.5** | **1.64×** |
| ViT-B/16 | 16 (128) | 47.0 | **78.3** | 73.5 | 72.0 | **1.67×** |
| ViT-B/16 | 64 (512) | 46.9 | **74.6** | 74.4 | 73.8 | **1.59×** |

![Region-Level Batching Throughput](assets/fig6_region_batching.png)

---

## Performance Profiling & Targeted Optimization (Experiment E)

Profiling 256 real image crops (8 Imagenette photos × 32 regions, `ResNet-50`, `FP16 AMP`, `cross_image`, `max_batch_size=32`) with `torch.profiler` (`ProfilerActivity.CPU` + `CUDA`) identified that **CPU PIL cropping/resizing and blocking H2D copies (`aten::copy_`, `aten::cat`, `aten::div`, `cudaDeviceSynchronize`) consumed 61.7% of wall-clock latency** (`749.8 ms` vs. `433.1 ms` GPU forward pass).

Controlled 10-trial interleaved A/B/C comparison ([exp_e_profiling.json](results/full_gpu/exp_e_profiling.json)):

| Pipeline Variant | Total Latency (ms) | Paired Δ vs Baseline [95% CI] | Preprocess (ms) | Forward (ms) | Throughput (reg/s) | Speedup | Peak VRAM (MiB) | Top-1 Agree vs PIL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`PIL CPU + NCHW`) | 1,215.1 ± 81.1 | — | 749.8 (61.7%) | 433.1 | 211.5 | 1.00× | 388.6 | 100.00% |
| Opt 1 (`Pinned H2D + GPU Crop/Resize`) | 508.7 ± 5.1 | −706.4 ms `[-755.4, -657.0]` | 60.5 (11.9%) | 428.4 | 503.3 | **2.39×** | 403.6 (+14.9) | 95.70% |
| Opt 2 (`Opt 1 + channels_last NHWC`) | **465.3 ± 11.6** | −749.8 ms `[-800.9, -700.1]` | 65.5 (14.1%) | **380.3** | **550.5** | **2.61×** | 422.2 (+33.6) | 95.70% |

`torch.profiler` confirmed Opt 2 switched cuDNN from NCHW kernels (`aten::cudnn_convolution = 289.3 ms`) to optimized NHWC Tensor Core kernels (`cutlass_tensorop_f16_s16816fprop_optimized_f16_128x64_64x3_nhwc_align8`, `240.5 ms`). Notably, **all 11/256 prediction discrepancies stem solely from PIL vs. PyTorch GPU bilinear interpolation differences**, not from `channels_last` (which introduced 0 additional flips).

![Profiling Bottleneck and Optimization A/B Comparison](assets/fig9_profiling_ab.png)

---

## Reproducibility

- Full step-by-step commands: [docs/reproducibility.md](docs/reproducibility.md)
- GPU shell scripts: [scripts/run_all_gpu.sh](scripts/run_all_gpu.sh) and [scripts/run_all_gpu.ps1](scripts/run_all_gpu.ps1)
- Colab / Kaggle notebook: [notebooks/colab_gpu_benchmark.ipynb](notebooks/colab_gpu_benchmark.ipynb) ([Open in Google Colab](https://colab.research.google.com/github/louielau0610/vision-inference-benchmark/blob/main/notebooks/colab_gpu_benchmark.ipynb))
- Raw machine-readable outputs: [results/full_gpu/](results/full_gpu/) (`environment.json`, `config_resolved.json`, `exp_a..e`, `report.md`)
- Regenerating all 10 SVG + PNG figures offline requires zero GPU compute:
  ```bash
  vision-bench report --input results/full_gpu --figures-dir assets
  ```

---

## Limitations

1. **Mobile GPU Thermal & SM Envelope**: Benchmarks were executed on an 80 W, 24-SM RTX 4060 Laptop GPU. While randomized trial interleaving controls drift across configurations, absolute throughput and TorchInductor's `max_autotune_gemm` behavior differ on datacenter GPUs (L4/A100/H100).
2. **ONNX Opset 17 ViT Export**: Legacy TorchScript ONNX export does not support `aten::_native_multi_head_attention` for `torchvision.models.vit_b_16` (logged explicitly in Experiment D and tracked in [docs/issues_backlog.md](docs/issues_backlog.md)).
3. **TensorRT & CLIP ViT-B/32 Not Executed Locally**: `TensorRTBackend` and `clip_vit_b_32` are implemented and integrated into the registry/CLI, but `tensorrt` and `open_clip_torch` were not installed on the local Windows host.
4. **Tail Confidence-Bin Sample Size**: On 3,925 Imagenette images, the highest ResNet-50 margin bin `[0.9, 1.0]` contains `n=18` images (wide Wilson upper bound despite 0 flips). Evaluating full ImageNet-1K (`n=50,000`) would tighten tail intervals.
5. **Single-GPU Scope**: Multi-GPU tensor/pipeline parallelism and dynamic serving queues (e.g., Triton Inference Server) are outside current scope.

---

## Roadmap

Tracked engineering issues and next steps are maintained in [docs/issues_backlog.md](docs/issues_backlog.md):

- Add PyTorch Dynamo ONNX exporter (`dynamo=True`, opset 18+) support to enable `vit_b_16` on ONNX Runtime CUDA.
- Evaluate `torch.compile(mode="reduce-overhead")` (CUDA Graphs) and run full suite on an A100/L4 with TensorRT FP16/INT8 engines.
- Benchmark `torchvision.ops.roi_align` and `torchvision.transforms.v2` GPU uint8 resizers to close the PIL vs. GPU interpolation parity gap.
- Add calibrated GPU INT8 (PTQ) reliability curves and `CLIP ViT-B/32` zero-shot ImageNet evaluation.

---

## References

- Paszke et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS 2024.
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016 (`ResNet50_Weights.IMAGENET1K_V2`).
- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021 (`ViT_B_16_Weights.IMAGENET1K_V1`).
- Howard et al., *Searching for MobileNetV3*, ICCV 2019 (`MobileNet_V3_Large_Weights.IMAGENET1K_V2`).
- Howard, *Imagenette: A Smaller Subset of 10 Easily Classified Classes from ImageNet*, fast.ai, 2019.
- Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014.
- Wilson, *Probable Inference, the Law of Succession, and Statistical Inference*, JASA 1927.
- McNemar, *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*, Psychometrika 1947.
