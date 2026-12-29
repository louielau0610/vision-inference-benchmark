# Benchmark Methodology & Statistical Experimental Design

This document details the measurement protocol, provenance safeguards, statistical estimators, and experimental controls enforced throughout `vision-inference-benchmark`.

## 1. Measurement Hygiene & Provenance

1. **Deterministic Seeds**: Python `random`, NumPy, PyTorch CPU, and CUDA RNGs are fixed and recorded per run (`seed=42` by default).
2. **Evaluation Mode**: All PyTorch models run strictly under `model.eval()`, `requires_grad_(False)`, and `torch.inference_mode()`.
3. **Explicit TF32 Control**: On Ampere/Ada/Hopper GPUs, TensorFloat-32 (`allow_tf32`) alters FP32 matmul/convolution mantissa precision from 23 bits to 10 bits. The strict IEEE FP32 reference disables TF32 (`torch.backends.cuda.matmul.allow_tf32 = False`, `cudnn.allow_tf32 = False`, `set_float32_matmul_precision("highest")`). TF32 is evaluated separately as `fp32_tf32`.
4. **Device Synchronization & Timing**:
   - **CUDA**: Warmup iterations execute outside the timer, followed by `torch.cuda.synchronize()`, per-iteration `torch.cuda.Event(enable_timing=True)` pairs, and a final `torch.cuda.synchronize()`.
   - **CPU**: `time.perf_counter()` after warmup.
5. **Stage Separation & Profiler Isolation**:
   - Experiment A measures pure device-resident forward latency alongside an explicit H2D + forward check.
   - Experiments C & E separate `preprocess_ms`, `inference_ms`, and `remaining_overhead_ms` inside `total_ms`.
   - Experiment E strictly separates single-run `torch.profiler` snapshots (which include Kineto instrumentation overhead) from uninstrumented multi-trial interleaved benchmarks (`K=10`).
   - Experiment D separates `export_or_compile_ms`, `init_ms`, `cold_start_ms`, and steady-state latency.
   - Experiment F separates pure uninstrumented online execution timing from a separate stage-breakdown pass (`low_precision_ms`, `confidence_ms`, `select_gather_ms`, `fp32_fallback_ms`, `scatter_ms`).
6. **Per-Run Provenance & Incremental Suite Manifest**:
   - Every run writes an immutable `runs/<run_id>/provenance.json` recording Run ID, experiment name, UTC timestamps, Git SHA, dirty flag, seed, model/weight metadata, dataset fingerprint, hardware/software snapshot, TF32 state, resolved config, execution status, and SHA-256 artifact checksums.
   - `suite_manifest.json` indexes each experiment independently so incremental re-runs never overwrite sibling experiment metadata. Legacy artifacts are migrated transparently with unverified historical fields tagged `legacy_unknown`.

## 2. Independent Trials & Thermal Drift Mitigation

Consecutive iterations inside a single timing loop share L2 cache state, GPU boost clock, and thermal envelope. Treating back-to-back iterations as independent trials understates uncertainty.

To prevent serial-correlation bias:
- Each configuration executes `K` **independent repeated trials** (`K=5` for Experiments A/D/F2, `K=10` for Experiments E and F).
- Within each trial round, configuration order (batch sizes, strategies, 2×2 cells, or adaptive precision policies) is **randomly permuted** (`randomize_order: true`).
- Trial means are summarized using **percentile bootstrap 95% confidence intervals** (2,000 resamples, fixed seed) and paired bootstrap difference intervals (`paired_difference_ci`).
- Pooled per-batch latencies report `P50`, `P95`, and `P99`, with automatic `quantile_warning` flags whenever `n < 20` (for P95) or `n < 100` (for P99).

## 3. Paired Reliability & 2×2 Attribution Analysis

### Experiment B — Precision vs. Reliability
- All precision modes evaluate the **exact same ordered images** (preserving incomplete final batches via `drop_last=False`) on verified **Imagenette2-320** mapped to ImageNet-1K class indices.
- Synthetic inputs are strictly tagged `is_real_dataset=False` and `task_accuracy_valid=False`; accuracy fields are forced to `None`.
- Precision policies distinguish strict IEEE `fp32`, `fp32_tf32`, AMP (`fp16_amp`, `bf16_amp`; FP32 master weights), explicit weight casting (`fp16_cast`, `bf16_cast`), and CPU `int8_dynamic`.
- Paired accuracy deltas use an **exact two-sided McNemar binomial test**.
- Margin stratification bins samples by FP32 margin $m_i = P_{\text{FP32}}^{(1)}(x_i) - P_{\text{FP32}}^{(2)}(x_i)$ with **Wilson score 95% confidence intervals**.

### Experiment E — 2×2 Controlled Parity Attribution
- Isolates preprocessing (`pil_cpu` vs. `gpu_tensor`) and memory layout (`nchw` vs. `channels_last`) across all four cells (`A`, `A2`, `B`, `C`) under identical weights, images, bounding boxes, precision, batch size, and seed.
- Computes all six pairwise audits (`A vs A2`, `A vs B`, `A vs C`, `A2 vs B`, `A2 vs C`, `B vs C`) including exact flip-set Jaccard identity and per-region flip trace logs, plus direct input-tensor diagnostics comparing PIL bilinear resampling against `F.interpolate(..., antialias=True/False)`.

## 4. Adaptive Precision Calibration & Risk Uncertainty (Experiment F)

- **Disjoint Stratified Split**: Imagenette2-320 (`n=3,925`) is partitioned with fixed seed `42` into **30% calibration (`n=1,178`)** and **70% held-out evaluation (`n=2,747`)**, preserving class proportions. All thresholds and policy parameters are fitted strictly on calibration data. Because Experiment B previously explored the full validation split, this reuse is explicitly disclosed in reports and documentation.
- **No FP32 Leakage**: Deployable policies compute confidence strictly from observable low-precision logits (`margin`, `max_prob`, `neg_entropy`, `logit_gap`). An `oracle_fp32_margin` upper bound is evaluated separately and tagged `oracle_only=True`.
- **Empirical Constraint vs. Statistical Guarantee**: Policy D selects the minimum-cost threshold satisfying empirical calibration disagreement $\le \varepsilon$, and independently computes exact one-sided 95% **Clopper–Pearson** upper bounds. Zero observed errors on finite $n_{\text{cal}}$ never implies zero true risk (e.g., at $n_{\text{cal}}=1,178$, $k=0$ yields a 95% Clopper–Pearson upper bound of $1 - 0.05^{1/1178} = 0.254\%$, so $\varepsilon \in \{0.01\%, 0.05\%, 0.10\%, 0.25\%\}$ are explicitly flagged `statistically_unresolved`).
- **FP32 Weight Isolation**: Under `fp16_cast`/`bf16_cast`, fallback executes on a separate deep copy of untouched original FP32 master weights (never upcasting truncated FP16/BF16 weights), and records the extra VRAM footprint transparently.
- **No Analytical Latency Substitution**: End-to-end latency is measured directly by executing the online gather/fallback/scatter engine; `low_ms + fallback_rate × fp32_ms` is computed solely as a theoretical baseline to expose real micro-batch overhead.

## 5. Strict No-Silent-Fallback Policy

When a backend, provider, or precision is unavailable, the runner logs the exact diagnostic reason, records `status="unsupported"`, and refuses to silently fall back to CPU or eager execution.
