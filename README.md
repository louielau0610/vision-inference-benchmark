# Vision Inference Benchmark

[![CI](https://github.com/louielau0610/vision-inference-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/louielau0610/vision-inference-benchmark/actions/workflows/ci.yml)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible ML systems benchmarking and statistical reliability framework answering a core vision inference engineering question:

> **How do batching, numerical precision, adaptive fallback, region-level serving, and inference backends affect the latency, throughput, memory footprint, and prediction reliability of vision models?**

Published GPU measurements in `results/` were collected on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB, Ada Lovelace SM 8.9, CUDA 12.6 for A–G6 and 12.4 for H)** using public models (`ResNet-50`, `ViT-B/16`, `MobileNetV3-Large`) and public datasets (`Imagenette2-320` and `COCO 2017`). Reproducible CPU-only and NVIDIA CUDA 12.6 Docker containers allow clean Linux execution, offline synthetic verification, and strict read-only artifact auditing.

---

## 1. Key Engineering Findings

1. **Low-precision prediction flips concentrate near decision boundaries, and observable low-precision margins predict them with `0.979–1.000` AUROC (Experiments B & F).**
   Across `58,875` paired Imagenette evaluations (`n = 3,925`), all `169` observed Top-1 flips occurred at `FP32 margin < 0.10`. On the disjoint 70% held-out evaluation split (`n = 2,747`), observable low-precision `margin` and `logit_gap` achieve **`0.979–1.000` AUROC**, whereas `max_prob` (`0.885–0.985`) and `neg_entropy` (`0.698–0.874`) require `4×–8×` higher fallback rates for the same residual disagreement bound.
2. **Controlled telemetry-verified FP32 stability auditing refines adaptive speedups (`2.465×` ViT-B/16, `2.128×` ResNet-50) and narrows historical latency attribution (Experiments G & G6).**
   Across `3` independent OS subprocess sessions with live 10 Hz NVML telemetry (`B = 32`, `n = 250`, strict FP32, `TF32 = False`), the historical `43%–44%` AMP-vs-Cast FP32 baseline discrepancy did not reproduce on the tested device: co-resident FP32 contexts agreed within `-0.23%` to `+1.12%` (`0.0` max logit diff, Top-10 operator-set `Jaccard = 1.0`, matching CUTLASS FP32 SDPA backend). Under matched telemetry-verified baselines (`BF16 AMP`, `margin τ = 0.02`, `n = 250` online subset):
   - **`ViT-B/16`**: **`2.465×`** (95% stratified paired ratio-of-means CI `[2.438, 2.493]`, `+2.40%` vs. static BF16; revises historical `2.71×` downward by ~`-9%`; both static and adaptive recorded `0/250` flips on this subset).
   - **`ResNet-50`**: **`2.128×`** (95% CI `[2.103, 2.152]`, `+11.84%` vs. static BF16; closely corroborates historical `2.16×`; `0/250` adaptive flips vs. `1/250` static flip).
   - **Experiment G6 (Isolated Residency Ablation)**: Isolating `R0` (`722.4 MiB`), `R1` (`+176.3 MiB` FP16 copy), `R2` (`+166.0 MiB` inert tensor), and `R3` (`898.7 MiB` Cast engine) across `12` fresh OS processes confirmed bitwise FP32 parity (`0.0` diff) and no statistically significant residency effect (`p = 0.66–0.83`), while live `hw_thermal_slowdown` honestly triggered `cross_session_stability = FAIL` (`28.82%` spread, `n = 3` blocks, `df = 2`).
3. **2×2 controlled ablation isolates multi-region preprocessing speedup (`2.78×`) and attributes 100% of Top-1 flips to pixel resampling rather than `channels_last` (Experiment E).**
   Moving `256` real region crops (`ResNet-50`, `fp16_amp`) from `PIL CPU + NCHW` (`710.2 ms`) to `GPU Tensor + channels_last` (`255.1 ms`) yields **`2.78×` speedup (`-64.1%` latency, `1,004 reg/s`)**. Direct pairwise audits confirm **`0/256` Top-1 flips** from `channels_last` alone (`gpu_nchw vs. gpu_channels_last`, `pil_nchw vs. pil_channels_last`), while PIL vs. GPU bilinear interpolation flips the exact same `11/256` low-margin regions (`Jaccard = 1.0`).
4. **Shared-image patch reuse + batched focal crops + `FP16 AMP` accelerates dual-view `ViT-B/16` region encoding by `4.11×` on 50 COCO 2017 scenes (Experiment F2).**
   Across `505` ground-truth boxes (`4–16`/image), sharing full-image patch encoding yields `1.93×`, batching `1.2×` focal crops (`B = 16`) reaches `2.23×`, and `FP16 AMP` achieves **`4.11×`** (`16.25 s → 3.95 s`, `127.8 reg/s`, mean feature cosine `0.999999`), whereas uncalibrated view-disagreement fallback fails (`Spearman ρ = 0.014, p = 0.748`).
5. **Cross-platform provenance, strict FP32 protocol enforcement, and zero-fallback backend guards.**
   Every published artifact is serialized in canonical UTF-8 LF with SHA-256 checksums across `suite_manifest.json` and isolated `runs/<run_id>/provenance.json`. Strict FP32 validators reject uniform `TF32=True` misconfigurations and incomplete trial counts, while ONNX Runtime raises `SilentFallbackError` instead of silently falling back to CPU.

---

## 2. Architecture Overview

```mermaid
flowchart LR
    subgraph Exec["Execution & Verification Layer"]
        DK["Docker Containers\n(CPU Py3.11 | CUDA 12.6 Py3.12)\nPinned Constraints + Non-Root"]
        CI["GitHub Actions CI\n(Ubuntu/Windows Provenance,\nPy3.11/3.12 Suite, Offline Docker CPU)"]
    end

    CFG["Configuration\n(YAML Suites + Constraints)"]
    DOC["Environment Doctor\n(CUDA, ORT CUDA EP, NVML,\nDependency & Write Probes)"]
    RUN["Experiment Runner\n(Experiments A–H,\nHistorical Dir Guards)"]
    MOD["Models & Backends\n(PyTorch Eager, ONNX Runtime,\ntorch.compile, Adaptive & Region Engines)"]
    TIM["Timing & Telemetry\n(CUDA Events, Sync Wall-Clock,\n10 Hz NVML Background Collector)"]
    STA["Statistical & Stability Analysis\n(Stratified Bootstrap CIs, McNemar,\nStrict FP32 & Regression Checks)"]
    PRV["Artifact Provenance\n(Run ID, SHA-256, Canonical LF,\nBuild vs. Runtime Metadata)"]
    REP["Reports & Visualizations\n(Verified report.md + SVG/PNG Figures)"]

    DK -. executes .-> DOC
    DK -. executes .-> RUN
    CI -. verifies .-> PRV
    CI -. tests .-> DK

    CFG --> RUN
    DOC --> RUN
    RUN --> MOD
    MOD --> TIM
    TIM --> STA
    STA --> PRV
    PRV --> REP
```

---

## 3. Quick Start with Docker

Reproducible containers support two explicit paths on Linux (no dataset or model weight download required for smoke workflows; `.git`, datasets, caches, and historical results are excluded from image builds).

### CPU-Only Path (Offline Synthetic Quickstart + Report + Provenance)
```bash
git clone https://github.com/louielau0610/vision-inference-benchmark.git
cd vision-inference-benchmark
make docker-quickstart
```
Runs the pinned CPU-only image (`python:3.11.11-slim-bookworm`, PyTorch `2.14.1+cpu`, ONNX Runtime `1.23.2` CPU, zero CUDA dependencies) with `--network none`: environment diagnostics, synthetic Experiments A/C/D, Markdown report + SVG/PNG figure generation, SHA-256 provenance verification, and host non-root permission checks into `outputs/docker_quickstart/`.

### NVIDIA CUDA 12.6 GPU Path (Requires NVIDIA Container Toolkit)
```bash
git clone https://github.com/louielau0610/vision-inference-benchmark.git
cd vision-inference-benchmark
make docker-smoke-gpu
```
Builds the pinned CUDA 12.6 image (`nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04`, PyTorch `2.14.1+cu126`, ONNX Runtime GPU `1.23.2`, `nvidia-ml-py 13.620.70`), verifies GPU visibility, real CUDA compute/event timing, live ONNX Runtime `CUDAExecutionProvider` execution, and read-only NVML telemetry (failing fast with non-zero exit code if any GPU requirement is unavailable), then executes a lightweight GPU smoke suite into `outputs/gpu_smoke/`.

### Verify Published Artifacts Inside Container (Read-Only)
```bash
make docker-verify
```

See [docs/deployment.md](docs/deployment.md) for custom `OUTPUT_DIR` / `DATA_DIR` / `CACHE_DIR` / `IMAGE_TAG` overrides, Docker Compose usage (`compose.yaml`), and non-root UID mapping.

---

## 4. Native Installation

```bash
# 1. Lightweight stdlib-only artifact verification (no PyTorch required)
pip install --no-deps -e .
vision-bench provenance --input results/full_gpu
vision-bench provenance --input results/baseline_stability
vision-bench provenance --input results/baseline_stability_g6
vision-bench provenance --input results/linux_docker_validation

# 2. Full runtime install using pinned constraints
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# CPU-only:
pip install --extra-index-url https://download.pytorch.org/whl/cpu -c constraints/cpu.txt -e ".[onnx]"

# NVIDIA CUDA 12.6 GPU (do not mix onnxruntime and onnxruntime-gpu):
# pip install --extra-index-url https://download.pytorch.org/whl/cu126 -c constraints/cuda.txt -e ".[onnx-gpu,telemetry]"

# 3. Verify environment consistency and diagnostics
python scripts/check_env_consistency.py --variant auto
vision-bench doctor

# 4. Run a fast synthetic CPU smoke benchmark (~1 minute)
vision-bench run --config configs/quickstart.yaml --output-dir outputs/quickstart
vision-bench provenance --input outputs/quickstart
vision-bench report --input outputs/quickstart
```

---

## 5. Benchmark Capabilities

| Experiment | CLI Command / Config | Core Research & Engineering Question | Artifacts & Docs |
|---|---|---|---|
| **A — Batch Size Scaling** | `vision-bench run --config configs/full_gpu.yaml --only exp_a` | Throughput saturation, amortized latency, VRAM scaling (`B = 1..128`) | [report.md](results/full_gpu/report.md), [fig1](assets/fig1_throughput_vs_batch_size.png), [fig8](assets/fig8_pareto_frontier.png) |
| **B — Precision vs. Reliability** | `vision-bench run --config configs/full_gpu.yaml --only exp_b` | Paired Top-1/Top-5 accuracy, logit MAE, KL, margin-binned flip rates (`n = 3,925`) | [docs/methodology.md](docs/methodology.md), [fig4](assets/fig4_precision_vs_agreement.png), [fig7](assets/fig7_flip_rate_vs_margin.png) |
| **C — Region Batching** | `vision-bench regions --config configs/regions.yaml` | Sequential vs. per-image vs. cross-image vs. dynamic micro-batching (`1..64` boxes) | [report.md](results/full_gpu/report.md), [fig6](assets/fig6_region_batching.png) |
| **D — Backend Comparison** | `vision-bench run --config configs/full_gpu.yaml --only exp_d` | PyTorch Eager vs. ONNX Runtime CUDA vs. `torch.compile` (compile, cold, steady) | [docs/issues_backlog.md](docs/issues_backlog.md), [fig5](assets/fig5_backend_speedup.png) |
| **E — Profiling & 2×2 Ablation** | `vision-bench profile --config configs/profiling.yaml` | `torch.profiler` vs. multi-trial 2×2 (`PIL/GPU × NCHW/NHWC`) parity attribution | [docs/methodology.md](docs/methodology.md), [fig9](assets/fig9_profiling_ab.png) |
| **F — Adaptive Precision** | `vision-bench adaptive --config configs/adaptive.yaml` | Calibrated low-precision fallback policies & online GPU latency (`B = 1..64`, `K = 10`) | [docs/adaptive_precision.md](docs/adaptive_precision.md), [fig10](assets/fig10_adaptive_risk_throughput_pareto.png)–[fig14](assets/fig14_adaptive_runtime_overhead.png) |
| **F2 — Region Vision Workload** | `vision-bench workload --config configs/region_workload.yaml` | Shared-image `ViT-B/16` patch pooling + batched focal crops on 50 COCO 2017 scenes | [docs/region_workloads.md](docs/region_workloads.md), [fig15](assets/fig15_region_workload_scaling.png) |
| **G — Telemetry & FP32 Stability** | `vision-bench stability --config configs/baseline_stability.yaml` | 10 Hz NVML telemetry, controlled FP32 stability (`G0`–`G5`), timing audit, `torch.profiler`, adaptive re-eval | [docs/baseline_stability.md](docs/baseline_stability.md), [docs/gpu_telemetry.md](docs/gpu_telemetry.md), [fig16](assets/fig16_fp32_baseline_contexts.png)–[fig20](assets/fig20_adaptive_controlled_reeval.png) |
| **G6 — Isolated Residency Ablation** | `vision-bench stability --config configs/residency_ablation_g6.yaml` | Fresh-process VRAM residency ablation (`R0`–`R3`, 12 PIDs, 6-stage memory lifecycle, raw telemetry) | [docs/baseline_stability.md](docs/baseline_stability.md), [report.md](results/baseline_stability_g6/report.md), [fig21](assets/fig21_isolated_residency_ablation.png) |
| **H — Linux compilation** | `vision-bench run --config configs/linux_docker_validation.yaml --only exp_h` | Per-pass latency, first-pass cost and prediction agreement across eager and compiled modes | [Method and results](docs/linux_docker.md), [Figure 22](assets/fig22_linux_docker_triton_compile.png) |

---

## 6. Performance and Reliability Results (Published RTX 4060 Measurements)

![Risk-Throughput Pareto Frontier](assets/fig10_adaptive_risk_throughput_pareto.png)

| Architecture (`B = 32`, RTX 4060 8 GiB) | Best Static Precision | Speedup vs. FP32 | Static Flips / 2,747 | Adaptive Margin τ=0.02 Speedup | Adaptive Residual Flips | Notes & Scope |
|---|---|---:|---:|---:|---:|---|
| **ResNet-50** | `fp16_amp` / `bf16_amp` | 2.57× / 2.47× (`2.38×` ctrl) | 2 (0.07%) / 11 (0.40%) | 2.24× / **2.128×** (`2.16×` hist) | **0** / **0** | Controlled 3-session CI `[2.103, 2.152]` on `n = 250` timing subset |
| **MobileNetV3-Large** | `fp16_cast` / `bf16_amp` | 1.98× / 1.62× | 4 (0.15%) / 37 (1.35%) | 1.57× / 1.16× (`1.53×` @ `B = 64`) | **0** / 4 (`0` @ `τ = 0.05`) | Launch-bound at `B ≤ 32`; static `fp16_cast` dominates |
| **ViT-B/16** | `fp16_cast` / `bf16_amp` | 3.11× / `2.524×` ctrl (`2.75×` hist) | **0** (0.00%) / 3 (0.11%) | 2.97× / **2.465×** (`2.71×` hist) | **0** / **0** | Controlled 3-session CI `[2.438, 2.493]` on `n = 250` subset (`0/250` flips for both static & adaptive) |

![Experiment E 2x2 Ablation](assets/fig9_profiling_ab.png)
![Experiment F2 Region Workload Scaling](assets/fig15_region_workload_scaling.png)

---

On Linux, compiling ViT-B/16 with BF16 and `reduce-overhead` cut steady-state pass time from 675.37 to 591.76 ms versus eager BF16 (1.14×) on 250 preloaded images at batch size 32. The same run was 2.88× faster than eager FP32. The first compiled pass took 18.43 seconds. [Experiment H](docs/linux_docker.md) reports all six model and batch combinations, including regressions.

## 7. Reproducibility and Artifact Verification

All committed artifacts under `results/` are serialized in canonical **UTF-8 LF** format (enforced by `.gitattributes` and `vision_bench.io_utils`) with SHA-256 checksums and exact byte counts tracked in `suite_manifest.json` and `runs/<run_id>/provenance.json`.

```bash
# Read-only verification of all four published suites (20/20, 9/9, 8/8, 6/6)
vision-bench provenance --input results/full_gpu
vision-bench provenance --input results/baseline_stability
vision-bench provenance --input results/baseline_stability_g6
vision-bench provenance --input results/linux_docker_validation

# Offline report regeneration (refuses tampered/unregistered artifacts unless --allow-unverified is passed)
vision-bench report --input results/full_gpu --figures-dir results/full_gpu/figures
vision-bench report --input results/baseline_stability --historical-results-dir results/full_gpu --figures-dir assets

# Generate an offline diagnostic report with links to source metrics
vision-bench diagnose --input results/full_gpu results/baseline_stability \
  results/baseline_stability_g6 results/linux_docker_validation \
  --json-out outputs/diagnosis.json --markdown-out outputs/diagnosis.md

# Run the automated CPU test suite
pytest -q -m "not gpu"
```

---

## 8. Documentation

- [Diagnostic reports](docs/agentic_diagnostics.md) — Trace findings to source measurements and interpret verification status.
- [docs/deployment.md](docs/deployment.md) — CPU & NVIDIA CUDA 12.6 Docker build/run, pinned constraints, non-root permissions, volume mounts, and Compose.
- [docs/reproducibility.md](docs/reproducibility.md) — Provenance model, canonical LF serialization, container build vs. runtime metadata, and historical migration audit.
- [docs/troubleshooting.md](docs/troubleshooting.md) — Diagnosing CUDA, ONNX Runtime GPU, NVML telemetry, permission, and artifact checksum errors.
- [docs/baseline_stability.md](docs/baseline_stability.md) — Experiments G & G6 controlled FP32 stability, isolated residency ablation, and adaptive re-evaluation.
- [docs/gpu_telemetry.md](docs/gpu_telemetry.md) — Read-only NVML telemetry collector, window alignment, timeout safety, and measured polling overhead.
- [docs/adaptive_precision.md](docs/adaptive_precision.md) — Experiment F held-out calibration, Clopper–Pearson bounds, and online latency attribution.
- [docs/region_workloads.md](docs/region_workloads.md) — Experiment F2 dual-view COCO 2017 region encoding and external captioner adapter.
- [docs/methodology.md](docs/methodology.md) — Statistical design, CUDA Event timing, and Experiment E 2×2 attribution.

---

## 9. Limitations

- **Hardware Scope**: Published GPU results in `results/` reflect a single 24-SM Ada Lovelace laptop GPU (RTX 4060, 8 GiB, CUDA 12.6 for A–G6 and 12.4 for H) subject to laptop thermal/power envelopes (as evidenced by Experiment G6 `cross_session_stability = FAIL` under active `hw_thermal_slowdown`). Speedups such as `2.465×` (`ViT-B/16`) and `2.128×` (`ResNet-50`) are specific to those measured conditions and do not guarantee identical ratios on other GPUs.
- **Synthetic Smoke vs. Real GPU Benchmarks**: Offline Docker smoke tests (`configs/docker_cpu_smoke.yaml`, `configs/docker_gpu_smoke.yaml`) validate execution correctness, backends, reporting, and provenance on synthetic inputs with `pretrained: false`; they are not formal performance benchmarks.
- **Finite-Sample Statistical Resolution & Historical Metadata**: On Imagenette's calibration split (`n_cal = 1,178`), zero observed residual disagreements yield a minimum exact 95% Clopper–Pearson upper bound of `0.254%`. In historical `results/baseline_stability/`, per-session adaptive TF32/fingerprint/expected-count records were not persisted and remain explicitly classified as `UNVERIFIABLE`.
- **Optional Backends**: `TensorRTBackend`, `vit_b_16` TorchScript ONNX export (`aten::_native_multi_head_attention`), and external VLM captioner weights are not bundled and are reported explicitly as unsupported or unexecuted.

---

## 10. License

MIT License. See [LICENSE](LICENSE).
