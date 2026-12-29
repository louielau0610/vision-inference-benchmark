# Benchmark Methodology & Statistical Experimental Design

This document details the measurement protocol, statistical estimators, and validity safeguards enforced throughout `vision-inference-benchmark`.

## 1. Measurement Hygiene

1. **Deterministic Seeds**: Python `random`, NumPy, PyTorch CPU, and CUDA RNGs are fixed and recorded per run (`seed=42` by default).
2. **Evaluation Mode**: All PyTorch models run strictly under `model.eval()`, `requires_grad_(False)`, and `torch.inference_mode()`.
3. **Explicit TF32 Control**: On Ampere/Ada/Hopper GPUs, TensorFloat-32 (`allow_tf32`) alters FP32 matmul/convolution mantissa rounding from 23 bits to 10 bits. The strict FP32 reference explicitly disables TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`, `cudnn.allow_tf32 = False`, `set_float32_matmul_precision("highest")`). TF32 is evaluated separately as `fp32_tf32` so its speed and numerical impact are isolated rather than confounded.
4. **Device Synchronization & Timing**:
   - **CUDA**: Warmup iterations execute outside the timer, followed by `torch.cuda.synchronize()`, per-iteration `torch.cuda.Event(enable_timing=True)` pairs, and a final `torch.cuda.synchronize()`.
   - **CPU**: `time.perf_counter()` after warmup.
5. **Pure Inference vs. End-to-End Separation**:
   - Experiment A measures pure device-resident forward latency alongside an explicit H2D + forward end-to-end check.
   - Experiment C and Experiment E separate `preprocess_ms` (cropping, resizing, normalization, H2D transfer) from `inference_ms` (model forward execution) and `total_ms`.
   - Experiment D separates `export_or_compile_ms`, `init_ms`, `cold_start_ms`, and steady-state latency.

## 2. Independent Trials & Thermal Drift Mitigation

Consecutive loop iterations inside a single timing loop are serially correlated (shared L2 cache state, GPU boost clock, and thermal envelope). Treating 30 back-to-back iterations as 30 independent trials underestimates standard errors.

To prevent this:
- Each configuration executes `K` **independent repeated trials** (default `K=5` for scaling/backends, `K=10` for A/B profiling).
- Within each trial round, configuration order (batch sizes, region strategies, or A/B pipeline variants) is **randomly permuted** (`randomize_order: true`), interleaving configurations across time to balance thermal throttling and frequency drift.
- Trial-level means are summarized for mean latency/throughput and **percentile bootstrap 95% confidence intervals** (2,000 resamples, fixed seed).
- Pooled per-iteration latencies are reported separately for tail quantiles (`P95`, `P99`), and `summarize_samples()` attaches an explicit `quantile_warning` whenever `n < 20` (for P95) or `n < 100` (for P99).

## 3. Paired Reliability Analysis

In Experiment B (Precision vs. Reliability):
- All precision modes evaluate the **exact same ordered images** (including the final incomplete batch via `drop_last=False`) on the verified **Imagenette2-320** validation set mapped to official ImageNet-1K class indices (validated programmatically against `weights.meta["categories"]`).
- Synthetic inputs are strictly tagged `is_real_dataset=False` and `task_accuracy_valid=False`; accuracy fields are forced to `None` so synthetic distributions are never misreported as real accuracy.
- Precision policies are separated cleanly:
  - `fp32`: IEEE FP32 (`allow_tf32=False`) — golden reference
  - `fp32_tf32`: FP32 with TensorFloat-32 enabled
  - `fp16_amp` / `bf16_amp`: Automatic Mixed Precision (`torch.amp.autocast`; FP32 master weights)
  - `fp16_cast` / `bf16_cast`: Explicit weight & input conversion (`model.half()` / `model.bfloat16()`)
  - `int8_dynamic`: Post-training dynamic INT8 quantization of Linear layers (CPU only)
- Paired accuracy changes use an **exact two-sided McNemar binomial test** on discordant sample pairs (`ref right / cand wrong` vs. `ref wrong / cand right`).
- **Confidence-Margin Stratification**: For each sample, we compute the FP32 probability margin $m_i = P_{\text{FP32}}^{(1)}(x_i) - P_{\text{FP32}}^{(2)}(x_i)$, bin samples into $[0.0, 0.1), [0.1, 0.3), [0.3, 0.5), [0.5, 0.7), [0.7, 0.9), [0.9, 1.0]$, and compute the Top-1 flip rate with **Wilson score 95% confidence intervals** per bin.

## 4. Strict No-Silent-Fallback Policy

When a backend, provider, or precision is unavailable (e.g., ONNX Runtime without `CUDAExecutionProvider`, `torch.compile` Inductor without Triton/C++ toolchain on Windows, or missing TensorRT), the runner logs the exact diagnostic reason, records `status="unsupported"`, and refuses to silently fall back to CPU or eager execution.
