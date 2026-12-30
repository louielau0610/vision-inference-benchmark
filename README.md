# Vision Inference Benchmark

A reproducible systems and statistical benchmarking framework answering a core ML deployment question:

> **How do batching, numerical precision, adaptive fallback, and inference backends affect the performance, memory footprint, and prediction reliability of vision models?**

All results, figures, and provenance audits in this repository are generated directly from real measured experiments on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB, Ada Lovelace SM 8.9, CUDA 12.6)** using public models (`ResNet-50`, `ViT-B/16`, `MobileNetV3-Large`) and public datasets (`Imagenette2-320` and `COCO 2017`).

---

## 1. Project Overview

Most vision inference benchmarks report throughput alone, omitting numerical drift, tail-latency spikes, provenance tracking, and multi-region serving bottlenecks. `vision-inference-benchmark` couples **systems profiling** with **statistical experimental design**:

- **Immutable Per-Run Provenance**: Isolated `runs/<run_id>/provenance.json` records (Git SHA, dirty flag, seed, dataset fingerprint, TF32 state, SHA-256 artifact hashes) indexed by an incremental `suite_manifest.json`.
- **Strict Reference & Fallback Guards**: IEEE FP32 reference explicitly disables TF32 (`allow_tf32=False`); ONNX Runtime enforces `CUDAExecutionProvider` verification (`SilentFallbackError` prevents silent CPU fallback); cast-mode adaptive fallback uses untouched FP32 master weights.
- **Randomized Interleaved Multi-Trial Measurement**: Independent trials (`K=5–10`) with randomized configuration order, CUDA Event timing, percentile bootstrap 95% CIs, Wilson/Clopper–Pearson binomial bounds, and exact McNemar paired tests.

![System Architecture](assets/system_architecture.png)

---

## 2. Key Results

1. **Low-precision flips concentrate at decision boundaries — and observable low-precision margins predict them with `0.980–1.000` AUROC (Experiments B & F).**
   Across 58,875 paired Imagenette evaluations (`n=3,925`), all `169` observed Top-1 flips occurred at `FP32 margin < 0.10`. On the disjoint 70% held-out split (`n=2,747`), observable low-precision `margin` and `logit_gap` achieve **0.979–1.000 AUROC** (matching the non-deployable FP32 oracle), whereas `max_prob` (`0.885–0.985`) and `neg_entropy` (`0.698–0.874`) require 4×–8× higher fallback rates for the same residual risk.
2. **Controlled GPU telemetry, isolated residency ablation, and stability auditing revise ViT-B/16 adaptive speedup (`2.46×`) and narrow historical FP32 attribution (Experiments F, G & G6).**
   Across 3 independent process-isolated sessions with live 10 Hz NVML telemetry (`B=32`, `n=250`, strict FP32, `TF32=False`), the historical 43%–44% AMP-vs-Cast FP32 discrepancy did **not** reproduce on the tested device: co-resident FP32 execution contexts agreed within `-0.23%` to `+1.12%` (`0.0` max logit diff, Top-10 operator-set `Jaccard=1.0`, matching observed CUTLASS FP32 SDPA backend). Supplemental **Experiment G6** isolated memory residency across 12 fresh OS processes (`R0=722.4 MiB`, `R1=+176.3 MiB` FP16 copy, `R2=+166.0 MiB` inert tensor, `R3=898.7 MiB` Cast engine), confirming bitwise parity (`0.0` diff) and no statistically significant residency latency effect (`p=0.66–0.83`, `n=3` balanced blocks under active `hw_thermal_slowdown`). Under matched telemetry-verified baselines (`BF16 AMP`, `margin τ=0.02`, `n=250` online subset), `ViT-B/16` delivers **`2.46×`** (`2.465×`, 95% ratio-of-means CI `[2.438, 2.493]`, `+2.40%` vs. static; revising historical `2.71×` downward by `-9%`; note both static and adaptive had `0/250` flips on this subset) and `ResNet-50` delivers **`2.13×`** (`2.128×`, 95% CI `[2.103, 2.152]`, `+11.84%` vs. static; corroborating historical `2.16×`), while launch-bound `MobileNetV3-Large B=32 τ=0.10` slows to **`0.94×`**. See [docs/baseline_stability.md](docs/baseline_stability.md) and [docs/gpu_telemetry.md](docs/gpu_telemetry.md).
3. **2×2 controlled ablation isolates multi-region optimization speedup (`2.78×`) and attributes 100% of numerical flips to pixel resampling rather than `channels_last` (Experiment E).**
   Moving 256 real region crops (`ResNet-50`, `fp16_amp`) from `PIL CPU + NCHW` (`710.2 ms`) to `GPU Tensor + channels_last` (`255.1 ms`) delivers **`2.78×` speedup (`-64.1%` latency, `1,004 reg/s`)**. Direct pairwise audits prove **`0/256` Top-1 flips** for both `gpu_nchw vs. gpu_channels_last` (`logit MAE 0.00047`) and `pil_nchw vs. pil_channels_last`, while `pil_nchw vs. gpu_nchw` and `pil_nchw vs. gpu_channels_last` flip the **exact same 11/256 low-margin regions (`Jaccard = 1.0`)** due to `0.282` uint8 pixel MAE between PIL bilinear and GPU `F.interpolate`.
4. **Shared-image patch reuse + batched focal crops + `FP16 AMP` speeds up dual-view `ViT-B/16` region encoding by `4.11×` on 50 COCO 2017 scenes — while naive view-disagreement fallback fails (Experiment F2).**
   Across `505` variable ground-truth boxes (`4–16`/image), sharing full-image ViT patch encoding yields `1.93×`, batching `1.2×` focal crops (`B=16`) reaches `2.23×`, and `FP16 AMP` achieves **`4.11×`** (`16.25 s → 3.95 s`, `127.8 reg/s`, mean feature cosine `0.999999`). Global-patch vs. local-CLS cosine exhibits no significant correlation with FP16 feature drift (`Spearman ρ = 0.014, p = 0.748`), confirming that uncalibrated adaptive fallback (`10.39 s`, `100%` fallback) should never be deployed without first validating task-native error correlation.
5. **Batching, backend, and Linux Triton `torch.compile` speedups separate launch-bound vs. compute-bound regimes (Experiments A, D & H).**
   At `B=32`, `FP16 AMP` scales `ViT-B/16` by `2.60×` and `ResNet-50` by `2.57×`, while `ONNX Runtime CUDA` delivers `1.88×` over Eager on `ResNet-50 FP32` (`B=1`). Whereas Windows-native `torch.compile` without Triton regressed on `ViT-B/16` (`0.63×–0.82×` in Experiment D), running inside a **non-root Linux CUDA Docker container with native Triton 3.2.0 (Experiment H)** flips the result: `torch.compile(mode="reduce-overhead")` with `BF16 AMP` delivers **`5.06×` vs. FP32 (`8.27×` vs. Eager BF16, `CV = 0.29%`)** on launch-bound `ResNet-50 B=1`, **`3.10×` vs. FP32 (`+35.7%` vs. Eager BF16, `-161 MiB` VRAM)** on `ResNet-50 B=32`, and **`2.88×` vs. FP32 (`+14.1%` vs. Eager BF16, `-166 MiB` VRAM, `0/250` flips)** on `ViT-B/16 B=32`. See [docs/linux_docker.md](docs/linux_docker.md).

---

## 3. Performance and Reliability Trade-offs

![Risk-Throughput Pareto Frontier](assets/fig10_adaptive_risk_throughput_pareto.png)

| Architecture (`B=32`) | Best Static Precision | Speedup vs. FP32 | Static Flips / 2,747 | Adaptive Margin τ=0.02 Speedup | Adaptive Residual Flips | When to Prefer Static vs. Adaptive |
|---|---|---:|---:|---:|---:|---|
| **ResNet-50** | `fp16_amp` / `bf16_amp` | 2.57× / 2.47× (`2.38×` ctrl) | 2 (0.07%) / 11 (0.40%) | 2.24× / **2.13×** (`2.16×` hist) | **0** / **0** | Static `fp16_amp` suffices for ≥99.9% parity; adaptive excels under `bf16` |
| **MobileNetV3-Large** | `fp16_cast` / `bf16_amp` | 1.98× / 1.62× | 4 (0.15%) / 37 (1.35%) | 1.57× / 1.16× (`1.53×` @ `B=64`) | **0** / 4 (`0` @ `τ=0.05`) | Static `fp16_cast` dominates at `B≤32`; adaptive `logit_gap` helps `bf16` at `B=64` |
| **ViT-B/16** | `fp16_cast` / `bf16_amp` | 3.11× / `2.52×` ctrl (`2.75×` hist) | **0** (0.00%) / 3 (0.11%) | 2.97× / **2.46×** (`2.71×` hist) | **0** / **0** | Static `fp16_cast` is flip-free; controlled `bf16_amp` retains 97.7% throughput at 0 flips |

Full held-out calibration tables, Clopper–Pearson statistical resolution analysis, stage-by-stage latency breakdowns, and real-vs-linear overhead comparisons are documented in [docs/adaptive_precision.md](docs/adaptive_precision.md).

![Real Measured Latency vs. Analytical Proxy](assets/fig12_threshold_vs_latency.png)

---

## 4. Region-Level Inference

Two complementary region workloads isolate multi-box serving mechanics under strict `(image_id, region_id, original_index)` parity verification:

1. **Generic Crop Micro-Batching & 2×2 Profiling Ablation (Experiments C & E)**: Cross-image crop batching achieves up to `3.05×` speedup over sequential inference with `100.00%` prediction parity; GPU crop preprocessing + `channels_last` delivers an additional `2.78×` end-to-end speedup (`710.2 ms → 255.1 ms`, `0/256` flips from `channels_last`, `11/256` identical flips from PIL-vs-GPU bilinear resampling).
2. **Dual-View Shared-Image + Batched Focal-Crop Encoding (Experiment F2)**: On 50 real COCO 2017 scenes (`505` GT boxes, `ViT-B/16`), shared full-image encoding + `crop_batch_size=16` + `FP16 AMP` reaches **`4.11×`** end-to-end speedup (`127.8 reg/s`, mean feature cosine `0.999999`). An optional `ExternalRegionCaptionerAdapter` supports local VLM captioners without bundling external weights.

![Experiment E 2x2 Ablation](assets/fig9_profiling_ab.png)
![Experiment F2 Region Workload Scaling](assets/fig15_region_workload_scaling.png)

See [docs/region_workloads.md](docs/region_workloads.md) for complete tables, evidence boundaries, and local adapter usage.

---

## 5. Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/louielau0610/vision-inference-benchmark.git
cd vision-inference-benchmark

# 2. Verify published benchmark artifacts (stdlib-only, no PyTorch required)
pip install --no-deps -e .
vision-bench provenance --input results/full_gpu

# 3. Install runtime & dev dependencies (CPU-only: replace onnx-gpu with onnx)
pip install -e ".[dev,onnx-gpu]"
vision-bench doctor

# 4. Run a fast CPU smoke test (~1 minute, no GPU required)
vision-bench run --config configs/quickstart.yaml
vision-bench report --input results/quickstart

# 5. Run the automated test suite (CPU + cross-platform integrity)
pytest -q -m "not gpu"
```

---

## 6. Experiment Overview

| Experiment | CLI Command / Config | Core Question | Detailed Docs & Artifacts |
|---|---|---|---|
| **A — Batch Size Scaling** | `vision-bench run --config configs/full_gpu.yaml --only exp_a` | Throughput saturation, amortized latency, VRAM scaling (`B=1..128`) | [report.md](results/full_gpu/report.md), [fig1](assets/fig1_throughput_vs_batch_size.png), [fig8](assets/fig8_pareto_frontier.png) |
| **B — Precision vs. Reliability** | `vision-bench run --config configs/full_gpu.yaml --only exp_b` | Paired Top-1/Top-5 accuracy, logit MAE, KL, margin-binned flip rates (`n=3,925`) | [docs/methodology.md](docs/methodology.md), [fig4](assets/fig4_precision_vs_agreement.png), [fig7](assets/fig7_flip_rate_vs_margin.png) |
| **C — Region Batching** | `vision-bench regions --config configs/regions.yaml` | Sequential vs. per-image vs. cross-image vs. dynamic micro-batching (`1..64` boxes) | [report.md](results/full_gpu/report.md), [fig6](assets/fig6_region_batching.png) |
| **D — Backend Comparison** | `vision-bench run --config configs/full_gpu.yaml --only exp_d` | PyTorch Eager vs. ONNX Runtime CUDA vs. `torch.compile` (compile, cold, steady) | [docs/issues_backlog.md](docs/issues_backlog.md), [fig5](assets/fig5_backend_speedup.png) |
| **E — Profiling & 2×2 Ablation** | `vision-bench profile --config configs/profiling.yaml` | Single-run `torch.profiler` vs. multi-trial 2×2 (`PIL/GPU × NCHW/NHWC`) parity attribution | [docs/methodology.md](docs/methodology.md), [fig9](assets/fig9_profiling_ab.png) |
| **F — Adaptive Precision** | `vision-bench adaptive --config configs/adaptive.yaml` | Calibrated low-precision fallback policies & real online GPU latency (`B=1..64`, `K=10`) | [docs/adaptive_precision.md](docs/adaptive_precision.md), [fig10](assets/fig10_adaptive_risk_throughput_pareto.png)–[fig14](assets/fig14_adaptive_runtime_overhead.png) |
| **F2 — Region Vision Workload** | `vision-bench workload --config configs/region_workload.yaml` | Shared-image ViT-B/16 patch pooling + batched focal crops on 50 COCO 2017 scenes | [docs/region_workloads.md](docs/region_workloads.md), [fig15](assets/fig15_region_workload_scaling.png) |
| **G — Telemetry & FP32 Stability** | `vision-bench stability --config configs/baseline_stability.yaml` | NVML telemetry, controlled FP32 stability (`G0`–`G5`), timing audit, `torch.profiler`, adaptive re-eval | [docs/baseline_stability.md](docs/baseline_stability.md), [docs/gpu_telemetry.md](docs/gpu_telemetry.md), [fig16](assets/fig16_fp32_baseline_contexts.png)–[fig20](assets/fig20_adaptive_controlled_reeval.png) |
| **G6 — Isolated Residency Ablation** | `vision-bench stability --config configs/residency_ablation_g6.yaml` | Fresh-process VRAM residency ablation (`R0`–`R3`, 12 PIDs, 6-stage memory lifecycle, full raw telemetry) | [docs/baseline_stability.md](docs/baseline_stability.md), [report.md](results/baseline_stability_g6/report.md), [fig21](assets/fig21_isolated_residency_ablation.png) |
| **H — Linux Docker & Triton Compile** | `bash scripts/run_docker_gpu.sh` / `vision-bench run --config configs/linux_docker_validation.yaml --only exp_h` | Non-root Linux CUDA Docker + Triton 3.2.0 `torch.compile` (`default` vs. `reduce-overhead`) across `B=1, 8, 32` | [docs/linux_docker.md](docs/linux_docker.md), [report.md](results/linux_docker_validation/report.md), [fig22](assets/fig22_linux_docker_triton_compile.png) |

---

## 7. Artifact Integrity & Reproducibility

Every published result under `results/full_gpu/` is serialized in canonical **UTF-8 LF** format (enforced via `.gitattributes` and `vision_bench.io_utils`) and tracked with per-run SHA-256 checksums and exact byte sizes in `suite_manifest.json` and `runs/<run_id>/provenance.json`.

- **Read-only artifact verification** (checks on-disk bytes against committed manifests; does not modify files or re-execute models):
  ```bash
  vision-bench provenance --input results/full_gpu
  vision-bench provenance --input results/baseline_stability
  vision-bench provenance --input results/baseline_stability_g6
  vision-bench provenance --input results/linux_docker_validation
  # Or inside a non-root Linux audit container (uid=10001, read-only mounts):
  docker build -f docker/Dockerfile.cpu --target audit -t vision-bench:audit .
  docker run --rm -v "${PWD}/results:/workspace/results:ro" vision-bench:audit provenance --input results/linux_docker_validation
  ```
- **Evidence-grounded automated diagnostics** (pure stdlib, zero-hallucination provenance sandbox + post-generation numeric/citation verifier; supports both `vision-inference-benchmark` and `DrosoNav` manifests):
  ```bash
  vision-bench diagnose --input results/full_gpu results/baseline_stability results/baseline_stability_g6 results/linux_docker_validation
  ```
  See [docs/agentic_diagnostics.md](docs/agentic_diagnostics.md) for the 3-layer verifier architecture and 20-case adversarial evaluation harness (`100%` unverified rejection, `0%` hallucination escape).

- **Regenerating reports and figures offline** (fails fast if any integrity check fails; cross-experiment historical overlays require an explicit verified `--historical-results-dir`):
  ```bash
  vision-bench report --input results/full_gpu --figures-dir results/full_gpu/figures
  vision-bench report --input results/baseline_stability --historical-results-dir results/full_gpu --figures-dir assets
  ```
- **Running selected or full GPU experiments** (supports `--dry-run`, `--only`, and `--output-dir`):
  ```bash
  bash scripts/run_all_gpu.sh --dry-run
  bash scripts/run_all_gpu.sh --only doctor,f,f2,provenance --output-dir results/custom_gpu
  # Windows PowerShell:
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_all_gpu.ps1 -DryRun
  ```

Full setup instructions, canonical serialization rules, warning vs. error semantics, legacy migration records, and Colab GPU notebook instructions are in [docs/reproducibility.md](docs/reproducibility.md) and [notebooks/colab_gpu_benchmark.ipynb](notebooks/colab_gpu_benchmark.ipynb).

---

## 8. Limitations

- **Finite-Sample Statistical Resolution**: On Imagenette's 30% calibration split (`n_cal = 1,178`), zero observed residual disagreements yield a minimum exact 95% Clopper–Pearson upper bound of `0.254%`, leaving tighter targets (`ε ≤ 0.25%`) statistically unresolved. In addition, Experiment B previously explored the full Imagenette validation split (`n = 3,925`).
- **Hardware Scope**: Measurements reflect a single 24-SM Ada Lovelace laptop GPU (RTX 4060, 8 GiB); `torch.compile` autotune thresholds and micro-batch fallback amortization will differ on datacenter GPUs (L4/A100/H100).
- **Optional Backends & External Workloads**: `TensorRTBackend` (`tensorrt` not installed locally), `vit_b_16` TorchScript ONNX export (`aten::_native_multi_head_attention`), and `ExternalRegionCaptionerAdapter` live VLM captioning (external decoder/memory weights not bundled) are explicitly logged as unsupported or unexecuted rather than extrapolated. See [docs/issues_backlog.md](docs/issues_backlog.md).

## License

MIT License. See [LICENSE](LICENSE).
