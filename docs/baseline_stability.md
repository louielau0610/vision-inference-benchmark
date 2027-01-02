# FP32 Baseline Stability Investigation, Isolated Residency Ablation & Controlled Re-evaluation (Experiments G & G6)

This document summarizes the Phase 2 and Phase 2.1 controlled investigation of the historical Experiment F FP32 baseline discrepancy on **NVIDIA GeForce RTX 4060 Laptop GPU** across two clean-tree, independently audited result suites:

1. **Experiment G (`results/baseline_stability/`)**: `run_id=20261230T034736Z_gbaselines_2415a4`, `git_commit=8b5c52caca739746316bf3ec3e742d3f9b2c94e1`, **`git_dirty=false`**, duration `1,472.5 s` (`24 min 32 s`), `9/9` artifacts verified.
2. **Experiment G6 Supplemental Isolated Residency Ablation (`results/baseline_stability_g6/`)**: `run_id=20261230T055613Z_g6isolated_ec31c3`, `git_commit=b8e009aec12a26d26036c7af914beb2d7f4481d6`, **`git_dirty=false`**, duration `484.5 s` (`8 min 5 s`), `8/8` artifacts verified.

Historical Experiment A–F2 artifacts in `results/full_gpu/` (`20/20` verified) and Experiment G raw artifacts in `results/baseline_stability/` (`9/9` verified) remain strictly untouched. Revised confidence intervals and post-hoc sensitivity statistics below are recomputed offline directly from those preserved raw JSON artifacts.

---

## 1. Executive Summary & Strict Evidence Boundaries (Q1–Q7)

1. **Historical 43%–44% FP32 Discrepancy Not Reproduced Under Controlled Execution (Q1).**
   Across **3 independent OS subprocess sessions × 10 balanced randomized blocks (`n = 30` trials/condition)** on the exact same `ViT-B/16` (`B = 32`, `n = 250`, strict FP32, `TF32 = False`, `cal_fp = b277fe3e6eb387b5`, `eval_fp = 960833a24c33db1a`, ordered timing subset fingerprint `b5c2a9a9694fba17`), all seven co-resident FP32 execution contexts (`G0`–`G3`) agreed within **`-0.23%` to `+1.12%`**, with zero statistically significant differences, `max_abs_logit_diff = 0.0` (`exact_bitwise_equal = True`), **Top-10 operator-set Jaccard similarity = `1.0`**, and **matching observed FP32 CUTLASS attention backend** (`fmha_cutlassF_f32_aligned_64x64_rf_sm80`).
2. **What Current Data Can — and Cannot — Establish (Causal Boundary, Q2 & Q4).**
   - **Supported**: The historical 43%–44% FP32 discrepancy was not reproduced under controlled execution on the tested device; live telemetry confirms this laptop GPU spans multiple real power/thermal latency regimes (`1,590 ms` in Exp G steady state, `1,727–2,304 ms` under active `hw_thermal_slowdown` in Exp G6, and a `3,954.4 ms` transient at `34.6 W / 1,373 MHz` during Stage D `t=7`).
   - **Not Proven**: Because historical Experiment F (`2026-12-29`) did not log hardware telemetry, current data **cannot** prove that the historical anomaly came solely from power limits, solely from temperature, that all AMP and Cast contexts are strictly equivalent across all regimes, or that no other hardware/software stack exhibits a similar discrepancy.
3. **Co-Residency Limitation of G0–G3 Corrected via Isolated-Process Experiment G6 (Q3).**
   Because `_run_core_session_inprocess()` instantiated all seven `G0`–`G3` handles simultaneously (`peak_memory_mb = 3,408.75 MiB` across all seven conditions), `G0`–`G3` evaluated FP32 execution paths under **shared VRAM residency**, not isolated extra memory residency. Supplemental **Experiment G6** isolated `R0` (`722.4 MiB` peak allocated), `R1` (`+FP16 copy`, `898.7 MiB`), `R2` (`+inert tensor`, `888.4 MiB`), and `R3` (`FP16 Cast engine`, `898.7 MiB`) into **12 fresh OS processes** across 3 balanced blocks: all 12 processes matched bitwise (`max_abs_logit_diff = 0.0`), and paired process-block differences were statistically indistinguishable from zero (`R1 vs R0: +1.78%, p=0.834`; `R2 vs R0: -2.89%, p=0.658`; `R1 vs R2: +4.82%, p=0.755`), while active `hw_thermal_slowdown` produced wide process-level uncertainty (`n = 3` blocks, `df = 2`).
4. **Same-Pass Wall-Clock Overhead Is `+0.104 ms`; `empty_cache` Sensitivity Is Dominated by a Single Excursion (Q5).**
   Same-pass `T3 − T2` averaged **`+0.104348 ms`** across 210 primary trials (`0.006%`). Legacy `T1 + empty_cache` averaged **`+16.5789%`** (95% CI `[+0.53%, +46.48%]`) across all 10 matched blocks, dropping to **`+2.3006%`** (95% CI `[-0.34%, +4.91%]`) in a post-hoc sensitivity check excluding anomalous block `t=7` (`3,954.409 ms`, `34.627 W`, `1,373.077 MHz`, `39` telemetry samples).
5. **Controlled Adaptive Precision Re-evaluation With Ratio-of-Means Speedup CIs (Q6).**
   Under matched `BF16 AMP` (`τ = 0.02`, `B = 32`, `n = 250` online timing subset, 3 independent sessions):
   - **`ViT-B/16`**: **`2.464905×`** (95% paired ratio-of-means bootstrap CI **`[2.438, 2.493]`**; `+2.4008%` vs. static BF16; `2/250` fallback; `0/250` flips for both static and adaptive). Revises historical `2.71×` downward by ~`-9%`.
   - **`ResNet-50`**: **`2.127619×`** (95% paired ratio-of-means bootstrap CI **`[2.103, 2.152]`**; `+11.8439%` vs. static BF16; `9/250` fallback; `0/250` adaptive flips vs. `1/250` static flip). Closely corroborates historical `2.16×`.
6. **Hardened Provenance, Cross-Session Validation & Regression Checks (Q7).**
   Re-auditing the published Experiment G primary suite through the hardened per-session & cross-session validator (`validate_multisession_consistency` + `aggregate_multisession_parity`) passes **8/8 checks (`comparability_valid = True`, `0` discrepancies)**, while ResNet-50 flags `clock_stability` (`WARN`, `17.1%` clock range) and Experiment G6 honestly flags `cross_session_stability` (`FAIL`, `28.82%` spread) and `trial_variance` (`WARN`, `14.64%` CV) under live thermal throttling.

---

## 2. Experiment G — Controlled FP32 Execution Contexts Under Shared Residency (`ViT-B/16` & `ResNet-50`, `B = 32`, `n = 250`)

> **Residency Scope Note**: In `_run_core_session_inprocess()`, all seven handles (`G0`–`G3`) remained co-resident in VRAM during timing (`peak_memory_mb = 3,408.75 MiB` for all seven conditions). Consequently, the table below isolates FP32 execution-path differences under matched shared VRAM residency; isolated memory residency effects are tested separately in **Section 3 (Experiment G6)**.

![FP32 Baseline Latency Across Precision Contexts](../assets/fig16_fp32_baseline_contexts.png)

### Primary Workload: `ViT-B/16`, `B = 32` (3 Independent Subprocess Sessions × 10 Trials = 30 Trials/Condition)

| Condition (Co-Resident VRAM: `3,408.75 MiB`) | N | Mean (ms) | Median (ms) | Std (ms) | CV (%) | IQR (ms) | P95 (ms) | 95% Bootstrap CI (ms) | Stratified Paired Δ vs. G0 (95% CI) | Sig? | Flagged Outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| `G0_standalone_fp32` | 30 | 1,589.54 | 1,570.68 | 46.25 | 2.91 | 69.54 | 1,686.69 | `[1,573.6, 1,607.0]` | Reference (`0.00%`) | — | 3 |
| `G1_amp_bf16_context` | 30 | 1,594.95 | 1,571.31 | 49.36 | 3.09 | 65.58 | 1,681.81 | `[1,578.8, 1,613.0]` | `+0.34%` `[-1.19%, +1.82%]` | No | 1 |
| `G1_amp_fp16_context` | 30 | 1,604.28 | 1,613.67 | 40.05 | 2.50 | 66.61 | 1,665.24 | `[1,590.0, 1,618.3]` | `+0.93%` `[-0.17%, +2.00%]` | No | 0 |
| `G2_cast_bf16_context` | 30 | 1,590.55 | 1,566.35 | 44.64 | 2.81 | 66.34 | 1,670.24 | `[1,575.0, 1,607.1]` | `+0.06%` `[-1.24%, +1.33%]` | No | 2 |
| `G2_cast_fp16_context` | 30 | 1,599.35 | 1,568.20 | 57.78 | 3.61 | 66.47 | 1,718.59 | `[1,580.3, 1,619.6]` | `+0.62%` `[-0.63%, +1.91%]` | No | 5 |
| `G3_residency_cast_copy` | 30 | 1,607.28 | 1,619.30 | 49.24 | 3.06 | 69.21 | 1,700.15 | `[1,589.9, 1,625.1]` | `+1.12%` `[-0.55%, +2.78%]` | No | 0 |
| `G3_residency_inert_tensor` | 30 | 1,585.86 | 1,568.69 | 35.38 | 2.23 | 57.77 | 1,644.63 | `[1,573.1, 1,598.6]` | `-0.23%` `[-1.57%, +1.13%]` | No | 0 |

- **Per-session `G0` means**: `session_0 = 1,576.12 ms`, `session_1 = 1,601.14 ms`, `session_2 = 1,591.37 ms` (between-session std `12.61 ms` vs. within-session std `46.69 ms`).
- **G5 Single-Condition Process Isolation** (9 unique OS PIDs, 5 trials × 3 sessions): `G0 = 1,604.84 ± 52.51 ms` (`722.38 MiB`), `G1_amp_bf16 = 1,549.24 ± 28.75 ms` (`722.38 MiB`), `G2_cast_bf16 = 1,580.34 ± 43.92 ms` (`898.72 MiB`).
- **Control Model (`ResNet-50`, `B = 32`, 3 sessions × 10 trials)**: `G0 = 562.40 ± 19.90 ms`, `G1_amp_bf16 = 560.52 ms (-0.33% [-2.24%, +1.67%])`, `G1_amp_fp16 = 555.30 ms (-1.26% [-2.99%, +0.53%])`, `G2_cast_bf16 = 559.69 ms (-0.48% [-2.11%, +1.28%])`, `G2_cast_fp16 = 561.78 ms (-0.11% [-2.12%, +2.07%])` (`max_abs_logit_diff = 0.0`).
- **Extended Batch Sizes (`ViT-B/16`, 1 session × 5 trials)**: `B=8` (`G0=1,628.5`, `G1=+0.02%`, `G2=+0.74%`), `B=16` (`G0=1,591.7`, `G1=-0.38%`, `G2=-0.01%`), `B=64` (`G0=1,632.4`, `G1=-1.03%`, `G2=-1.88%`).

![Aligned GPU Telemetry Timeline](../assets/fig17_gpu_telemetry_timeline.png)
![Cross-Session & Order Stability](../assets/fig18_order_and_cross_session.png)

---

## 3. Experiment G6 — Isolated-Process GPU Memory Residency Ablation (`results/baseline_stability_g6/`)

To isolate extra GPU memory residency without co-resident sibling models, **Experiment G6** (`run_id=20261230T055613Z_g6isolated_ec31c3`, `git=b8e009aec1`, `git_dirty=false`, `484.52 s`) executed **4 conditions × 3 balanced blocks = 12 independent OS processes** (`12` unique PIDs) on `ViT-B/16` (`B = 32`, `n = 250`, strict FP32, `TF32 = False`, verified `timing_subset_fingerprint = b5c2a9a9694fba17`, `2` warmups + `1` parity pass + `5` timed trials per process, full raw `100 ms` NVML telemetry preserved for all `12` processes = `2,517` samples).

![Experiment G6 Isolated Memory Residency Ablation](../assets/fig21_isolated_residency_ablation.png)

### 3.1 Verified Isolated VRAM Lifecycle (Mean Across 3 Independent Processes)

| Condition | Before Load Alloc (MiB) | After Inputs Staged (MiB) | After FP32 Load (MiB) | After Extra Residency Alloc (MiB) | Extra Alloc Δ (MiB) | Timed Peak Alloc (MiB) | Timed Peak Reserved (MiB) | NVML Used Mean / Max (MiB) | Max Logit Diff (All 3 Blocks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_standalone_fp32` | 0.00 | 143.55 | 473.78 | **473.78** | `+0.00` | **722.38** | **844.0** | 2,131.4 / 2,138.1 | `0.00e+00` (`bitwise=True`) |
| `R1_fp32_plus_fp16_model_copy` | 0.00 | 143.55 | 473.78 | **650.13** | **`+176.35`** | **898.72** | **1,004.0** | 2,295.4 / 2,297.7 | `0.00e+00` (`bitwise=True`) |
| `R2_fp32_plus_inert_tensor` | 0.00 | 143.55 | 473.78 | **639.78** | **`+166.00`** | **888.38** | **1,010.0** | 2,109.9 / 2,303.6 | `0.00e+00` (`bitwise=True`) |
| `R3_cast_fp16_engine_context` | 0.00 | 143.55 | —* | **650.13** | **`+176.35`** | **898.72** | **1,004.0** | 2,064.5 / 2,304.6 | `0.00e+00` (`bitwise=True`) |

*\*In `R3`, `AdaptivePrecisionEngine` constructs the FP32 model and FP16 cast copy jointly.*

- **Allocator Rounding Explanation (`R1` vs. `R2`)**: Both `R1` and `R2` target the exact FP16 parameter + buffer footprint (`173,135,312` raw bytes = `165.1147 MiB`). Actual PyTorch allocated memory differs by **`R2 − R1 = -10.35 MiB`** (`166.00` vs. `176.35 MiB`) while peak reserved memory differs by **`+6.0 MiB`** (`1,010.0` vs. `1,004.0 MiB`), because `R1` allocates ~150 separate parameter/buffer tensors (each rounded up to CUDA caching allocator alignment granules), whereas `R2` allocates a single contiguous `uint8` tensor.

### 3.2 Process-Level Latency & Paired Block Analysis (`n = 3` Independent Balanced Blocks, `df = 2`)

> **Statistical Unit of Analysis**: The primary independent unit is the **isolated OS process / paired block (`n = 3` blocks)**. The 5 trials within each process are correlated repeats and are NOT treated as independent processes.

| Condition | Unique PIDs | Process Mean (ms) | Between-Proc SD (ms) | Within-Proc SD (ms) | Per-Block Process Means `[b0, b1, b2]` (ms) |
|---|---:|---:|---:|---:|---|
| `R0_standalone_fp32` | 3 | **1,967.80** | 35.23 | 51.40 | `[1,937.84, 2,006.61, 1,958.94]` |
| `R1_fp32_plus_fp16_model_copy` | 3 | **2,002.88** | 289.42 | 174.61 | `[1,726.70, 2,303.93, 1,978.00]` |
| `R2_fp32_plus_inert_tensor` | 3 | **1,910.86** | 156.83 | 55.64 | `[2,057.69, 1,745.65, 1,929.24]` |
| `R3_cast_fp16_engine_context` | 3 | **2,019.68** | 242.46 | 106.07 | `[2,089.28, 1,750.03, 2,219.72]` |

| Paired Process-Block Comparison (`n = 3`, `df = 2`) | Mean Δ (ms) | Relative Δ (%) | Paired `t` 95% CI (ms) | Paired `t` `p`-value | Per-Block Δ `[b0, b1, b2]` (ms) | Sig? |
|---|---:|---:|---|---:|---|---|
| `R1 (+FP16 Copy) − R0 (Standalone)` | `+35.08` | `+1.78%` | `[-597.39, +667.55]` | `0.834` | `[-211.1, +297.3, +19.1]` | No |
| `R2 (+Inert Tensor) − R0 (Standalone)` | `-56.93` | `-2.89%` | `[-533.54, +419.68]` | `0.658` | `[+119.9, -261.0, -29.7]` | No |
| `R3 (Cast Engine) − R0 (Standalone)` | `+51.88` | `+2.64%` | `[-625.48, +729.24]` | `0.773` | `[+151.4, -256.6, +260.8]` | No |
| `R1 (+FP16 Copy) − R2 (+Inert Tensor)` | `+92.01` | `+4.82%` | `[-1,016.42, +1,200.45]` | `0.755` | `[-331.0, +558.3, +48.8]` | No |

- **Interpretation & Honest Uncertainty Limit**: No statistically significant residency effect was detected, and per-block differences alternated sign across blocks (`p = 0.66–0.83`). At the same time, NVML logged active `hw_thermal_slowdown` at `76.8–78.3 °C` in 10 of 12 processes, causing Stage G to flag `cross_session_stability = FAIL` (`28.82%` spread on `R1`) and `trial_variance = WARN` (`14.64%` CV on `R1`). With `n = 3` independent process blocks (`df = 2`) under thermal throttling, G6 **cannot rule out small residency effects (`< 5%–10%`)**, while providing no evidence of a large systematic residency effect approaching the historical `43%–44%` gap.

### 3.3 Historical G6 Audit Notes & Read-Only Errata (Phase 2.2)

Preserved historical G6 artifacts in `results/baseline_stability_g6/` (`8/8` verified) are strictly unmodified. Read-only auditing documents two scope clarifications fixed in code for all future runs:

1. **Logits Fingerprint Scope (`legacy_prefix_32bytes_sha256_16hex_v1` vs. `sha256_dtype_shape_c_contiguous_v2`)**:
   - In the preserved historical G6 artifact, `logits_fingerprint = 64204c9c6b73bb56` (16-hex) hashed only the first 32 raw bytes (8 `float32` values) of the `(250, 1000)` logits array. Full-array numerical parity was still independently verified at runtime across all 12 processes via complete-array `np.array_equal` and `np.abs` (`max_abs_logit_diff = 0.0`, `exact_bitwise_equal = True`).
   - Updated code replaces this with `fingerprint_ndarray()` (`sha256_dtype_shape_c_contiguous_v2`), a full-array 64-hex SHA-256 digest explicitly incorporating canonical dtype, shape, C-contiguous order, and all array bytes. `classify_logits_fingerprint()` explicitly distinguishes legacy prefix digests from full-array v2 digests.
2. **Read-Only Telemetry Window Realignment Erratum (`1 / 60` Historical G6 Trials)**:
   - Re-evaluating stored per-trial telemetry summaries against preserved raw `100 ms` timestamps (`audit_trial_telemetry_alignment()`, closed interval `[start_mono, end_mono]`) finds **`0 / 360`** mismatches in `results/baseline_stability/` primary + control sessions and **`1 / 60`** mismatch in `results/baseline_stability_g6/`:
     - `g6_block_0_R1_fp32_plus_fp16_model_copy`, `trial_index = 2` (`start_mono = 203545.9007009`, `end_mono = 203547.5420114`): online summary recorded `16` samples, whereas post-stop raw realignment contains **`17`** samples (sample #17 timestamped `203547.5415725`, `0.4389 ms` before `end_mono`, captured in-flight before the background NVML poll finished appending).
   - Updated runners now stop the collector first and recompute all trial windows (and G6 `during_timed_trials_peak` NVML bounds) from the immutable post-stop sample list via `TelemetryCollector.finalize_trial_windows()`.

---

## 4. Timing Methodology (Stage D), `empty_cache` Sensitivity & Operator Profiling (Stage E)

![Timing Methodology Comparison](../assets/fig19_timing_methodology_comparison.png)

### 4.1 Same-Pass Host Overhead vs. Cross-Trial Schedule Comparison
- **(A) Same-Pass Synchronized Wall-Clock Minus Whole-Pass CUDA Event (`T3 − T2` on identical passes)**:
  - Primary Experiment G (`n = 210` passes): mean **`+0.104348 ms`**, median `+0.0941 ms`, P95 `+0.1302 ms`, 95% bootstrap CI `[+0.0973, +0.1137] ms` (`0.006%` of pass time).
  - Stage D `T2`/`T3` passes (`n = 20` passes): mean **`+0.1707 ms`**, median `+0.1110 ms`, 95% CI `[+0.1097, +0.2749] ms`.
- **(B) Cross-Trial Comparison of Separately Scheduled `T3` vs. `T2` Passes** (`10` pairs in Stage D):
  - `T2_whole_pass_cuda_event = 1,615.60 ± 43.53 ms` vs. `T3_sync_wall_clock = 1,614.77 ± 89.06 ms` -> cross-trial diff **`-0.83 ms`** (95% CI `[-60.26, +69.11] ms`). This wide interval reflects inter-pass laptop thermal/boost variance between separate executions and must **not** be interpreted as host-side synchronization overhead.
- **H2D End-to-End Transfer (`H2D_end_to_end_T2`)**: `1,640.01 ± 54.07 ms` (`+24.4 ms` / `+1.51%` vs. pre-staged `T2`); cold warmup trajectory `[1,824.0 ms, 1,549.8 ms]`.

### 4.2 `empty_cache` Full-Sample vs. Post-Hoc Sensitivity & `reset_peak_memory()` Audit

| Analysis Scope (`T1 + empty_cache` vs. `T1`) | Matched Blocks | `T1` Mean (ms) | `T1 + empty_cache` Mean (ms) | Paired Mean Δ (ms) | Relative Δ (%) | 95% Paired Bootstrap CI |
|---|---:|---:|---:|---:|---:|---|
| **Primary (All Raw Blocks Retained)** | 10 | 1,596.21 | 1,860.85 | `+264.64` | **`+16.5789%`** | `[+0.53%, +46.48%]` |
| **Post-Hoc Sensitivity (Excluding Block `t=7`)** | 9 | 1,591.61 | 1,628.23 | `+36.62` | **`+2.3006%`** | `[-0.34%, +4.91%]` |

- **Anomalous Trial `t=7` (Retained in Primary Estimate)**: Latency `3,954.409 ms` (`8` batches `[601.4, 966.5, 821.0, 330.1, 447.7, 406.5, 237.4, 143.9]` ms), mean power `34.627 W`, mean SM clock `1,373.077 MHz` (min `690 MHz`), `39` in-window NVML samples, P-states `['P0', 'P3']`, clock reasons `['gpu_idle', 'sw_power_cap', 'sw_thermal_slowdown']`.
- **Sensitivity Discipline**: The `9`-block sensitivity analysis is explicitly **post-hoc** and must never be reported in isolation without the full `10`-block primary result; conversely, a single non-replicated excursion (`t=7`) is **not** causal proof that `empty_cache()` triggers power caps.
- **Four-Part `reset_peak_memory()` Distinction**: Because `reset_peak_memory()` executes `gc.collect()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, and `torch.cuda.reset_peak_memory_stats()` **before** the timed window begins, four distinct effects must not be conflated:
  1. **Cache reset intervention** (invoking `reset_peak_memory()` between passes),
  2. **Direct pre-window cache-clearing cost** (excluded from the CUDA Event bracket),
  3. **Subsequent inference latency impact** (allocator block reallocation during timed inference; consistent with the `+2.30%` post-hoc sensitivity estimate, CI `[-0.34%, +4.91%]`), and
  4. **Coincident hardware state changes** (transient power/thermal drops occurring during a pass, as seen in `t=7`).

### 4.3 Stage E `torch.profiler` Operator Scope (Separate From Timed Trials)
- Comparing single-pass (`[32, 3, 224, 224]`) `torch.profiler` summaries for `G0_standalone_fp32`, `G1_amp_bf16_context`, and `G2_cast_bf16_context`:
  - **Top-10 operator-set Jaccard similarity = `1.0`**.
  - **Matching observed FP32 CUTLASS attention backend**: `fmha_cutlassF_f32_aligned_64x64_rf_sm80` (`~49–53 ms`), alongside `ampere_sgemm_128x64_tn` (`~304–336 ms`) and `1,798–1,800` total operator calls.
  - **Scope Boundary**: This confirms identical Top-10 operator sets and observed SDPA attention backends on the profiled batch; it does **not** claim exhaustively identical low-level kernel schedules across every unprofiled input shape or runtime state.
- As a reference contrast, `static_bf16_amp` dispatches `fmha_cutlassF_bf16_aligned_64x64_rf_sm80` (`6.6 ms`) and BF16 Tensor Core GEMMs (`88.4 ms`), plus `25.0 ms` in autocast `cast_copy`.

---

## 5. Exploratory Regression & Raw Telemetry Availability

- In exploratory OLS across `n = 210` primary Experiment G trials (`R² = 0.232`, `adj R² = 0.181`, residual SD `42.1 ms`), none of the 6 FP32 context indicators are statistically significant (`p = 0.13–0.82`), whereas `power_draw_w` (`t = +4.88, p = 2.15e-6`) and `sm_clock_mhz` (`t = +3.97, p = 1.0e-4`) are strongly associated (strictly **associational**, not causal, since dynamic telemetry covariates are co-determined with thermal pulses). Execution position shows mild warming drift (`Spearman ρ = +0.146, p = 0.035, +0.33 ms/step`).
- **Historical Raw Telemetry Availability**: In `results/baseline_stability/exp_g_telemetry_samples.json`, full point-by-point samples exist for `primary_sessions` and `control_sessions`, whereas secondary phases (`timing_methodology`, `workload_history`, `process_isolation`, `adaptive_reevaluation`) have **raw telemetry unavailable** (window summaries are preserved verbatim without interpolation). All new experiments — including `results/baseline_stability_g6/exp_g6_telemetry_samples.json` — persist raw telemetry across all enabled phases.

---

## 6. Controlled Adaptive Precision Re-evaluation (`BF16 AMP`, `τ = 0.02`, `B = 32`, 3 Sessions)

![Controlled Re-evaluation of Adaptive Precision](../assets/fig20_adaptive_controlled_reeval.png)

> **Strict Scope & Statistical Disclosure**:
> 1. Metrics below reflect the **`n = 250` online held-out timing subset** (`timing_subset_fingerprint = b5c2a9a9694fba17`). Full held-out offline reliability (`n = 2,747`) is reported separately in [docs/adaptive_precision.md](adaptive_precision.md) and is never merged with `n = 250`.
> 2. Speedup 95% CIs below are computed directly via **stratified paired ratio-of-means bootstrap** (`mean(FP32) / mean(candidate)` resampling paired blocks jointly within each of the 3 sessions).
> 3. **No Prediction-Quality Claim on ViT-B/16 Online Subset**: On this `250`-image subset, **both** Static BF16 AMP and Adaptive BF16 AMP recorded **`0/250` Top-1 flips** (`90.40%` ground-truth accuracy for all three policies); therefore, this online subset alone does **not** demonstrate prediction-quality improvement for ViT-B/16.
> 4. **Cross-Session Comparability, Strict FP32 Enforcement & Expected Count Validation (Phase 2.2–2.3)**:
>    - New runs validate every adaptive re-evaluation session through `validate_adaptive_reeval_sessions()` (enforcing strict FP32 `tf32_matmul_allowed == False` and `tf32_cudnn_allowed == False` even when all sessions identically violate TF32, exact configured `expected_num_sessions`, exact per-policy `range(expected_trials_per_session)` coverage never inferred from observed max `trial_index`, `timing_subset_fingerprint`, `model`, `batch_size`, `low_precision`, `margin_threshold`, unique `session_id`s, and required-field presence), while strictly separating **configuration comparability (`comparability_valid`)** from **observed reliability consistency (`reliability_consistency`)**. Shared multisession validators (`validate_multisession_consistency()` / `evaluate_performance_stability()` used by Experiments G and G6) enforce the same strict FP32 TF32-disabled invariant. Whenever `comparability_valid` is `False`, pooled speedups, confidence intervals, and paired statistics are suppressed (`None`) and excluded from formal reports and Figure 20.
>    - In the preserved historical `results/baseline_stability/` run (`audit_historical_adaptive_reevaluation()`), all present top-level fields and all `90` paired trials/model (`3` sessions × `10` trials × `3` policies) pass trial-level pairing checks, whereas `sessions`, `expected_num_sessions`, `expected_trials_per_session`, `per_session_tf32_state`, `per_session_fingerprints`, and `per_session_reliability_250` were not persisted in that earlier schema (`reliability_250` was stored from `session_0` only). Those missing historical fields are explicitly classified as **`UNVERIFIABLE`** — they are never fabricated and never marked `PASS`.

| Model (`B=32`, 3 Sessions × 10 Trials) | Strict FP32 (ms) | Static BF16 AMP (ms) | Static Speedup (95% Ratio CI) | Adaptive τ=0.02 (ms) | Adaptive Speedup (95% Ratio CI) | Overhead vs. Static | Online FB (`n=250`) | Flips vs. FP32 (`n=250`) | GT Acc (`n=250`) | Historical Exp F Speedup |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---|
| **ViT-B/16** | `1,612.0814` | `638.6803` | **`2.524×`** `[2.494, 2.554]` | `654.0136` | **`2.464905×`** **`[2.438, 2.493]`** | `+15.33 ms` (`+2.4008%`) | `0.80%` (2/250) | `0` (Static: `0`) | `90.40%` (all 3) | `2.71×` *(elevated by slower historical FP32)* |
| **ResNet-50** | `559.9740` | `235.3214` | **`2.380×`** `[2.350, 2.411]` | `263.1927` | **`2.127619×`** **`[2.103, 2.152]`** | `+27.87 ms` (`+11.8439%`) | `3.60%` (9/250) | `0` (Static: `1`) | `88.00%` (Static: `87.60%`) | `2.16×` *(consistent within `-1.5%`)* |

### 6.1 Verified Full-Metadata Follow-Up Run (`results/adaptive_reeval_verified/`)

To close the historical `UNVERIFIABLE` per-session comparability gap without altering `results/baseline_stability/`, an isolated follow-up run (`run_id = 20270102T141235Z_gbaselines_3d8aec`, `git_commit = fa73e345913c`, `git_dirty = false`, `8/8` verified artifacts, `configs/adaptive_reeval_verified.yaml`) re-executed the exact `BF16 AMP` (`τ = 0.02`, `B = 32`, `n = 250`, `timing_subset_fingerprint = b5c2a9a9694fba17`, `TF32 = False`) adaptive comparison across **3 independent OS processes × 10 interleaved paired blocks per model** on the **identical** Windows 11 / RTX 4060 Laptop GPU / CUDA 12.6 / PyTorch 2.14.1+cu126 environment.

Both models pass `validate_adaptive_reeval_sessions()` (`comparability_valid = True`, `status = PASS`, `cross_session_reliability_consistent = True`, `0` configuration discrepancies, and `max_abs_logit_diff = 0.0` cross-process strict FP32 parity across all 6 PIDs), with live `10 Hz` NVML telemetry retained across all 180 timed trials (`100.0%` coverage). All sessions are retained without filtering, including thermal-throttling session `s2`:

- **`ViT-B/16`** (`3` PIDs `24284 / 61032 / 59864`, `77.0–78.3 °C`, mean SM clock `1,980–2,053 MHz`, active `hw_thermal_slowdown` & `sw_power_cap`):
  - Per-session adaptive speedups: `s0 = 2.441×` (`1,636.12 / 670.34 ms`), `s1 = 2.459×` (`1,741.68 / 708.18 ms`), `s2 = 1.937×` (`1,739.54 / 898.12 ms`).
  - Pooled (valid comparability, stratified paired ratio-of-means 95% CI): **Static BF16 `2.412×` `[2.292, 2.516]`**, **Adaptive `τ = 0.02` `2.248×` `[1.929, 2.464]`** (`+7.31%` vs. static); per-session online `n = 250` reliability identical across all 3 PIDs (`2/250` = `0.80%` fallback, `0/250` flips for both static and adaptive, `90.40%` GT accuracy).
  - Retained FP32 stability audit (`overall = WARN`): `cross_session_stability = WARN` (`6.19%` spread), `clock_stability = WARN` (`19.9%` drop `[1,592, 2,424]` vs. `1,989 MHz`).
- **`ResNet-50`** (`3` PIDs `37000 / 73256 / 76788`, `77.6–78.2 °C`, mean SM clock `2,132–2,231 MHz`, active `hw_thermal_slowdown` & `sw_power_cap`):
  - Per-session adaptive speedups: `s0 = 2.105×` (`599.44 / 284.72 ms`), `s1 = 2.072×` (`596.40 / 287.88 ms`), `s2 = 1.756×` (`595.92 / 339.28 ms`).
  - Pooled (valid comparability, stratified paired ratio-of-means 95% CI): **Static BF16 `2.317×` `[2.201, 2.397]`**, **Adaptive `τ = 0.02` `1.965×` `[1.761, 2.097]`** (`+17.93%` vs. static); per-session online `n = 250` reliability identical across all 3 PIDs (`9/250` = `3.60%` fallback, `1/250` static flip → `0/250` adaptive flips, `88.00%` adaptive vs. `87.60%` static GT accuracy).
  - Retained FP32 stability audit (`overall = FAIL`): `cross_session_stability = PASS` (`0.59%` spread), `clock_stability = FAIL` (`23.4%` drop `[1,680, 2,550]` vs. `2,192 MHz`).

Full per-session breakdown and Figure 20 live in [results/adaptive_reeval_verified/report.md](../results/adaptive_reeval_verified/report.md); see also the unified [Evidence Index](reproducibility.md#5-evidence-index).

---

## 7. Reproducibility Commands

```bash
# 1. Verify all committed suites (read-only, stdlib-only, no PyTorch required)
vision-bench provenance --input results/full_gpu
vision-bench provenance --input results/baseline_stability
vision-bench provenance --input results/baseline_stability_g6

# 2. Regenerate standalone Experiment G report (without external historical overlay)
vision-bench report --input results/baseline_stability --figures-dir results/baseline_stability/figures

# 3. Regenerate Experiment G report WITH explicitly verified historical Experiment F overlay
vision-bench report --input results/baseline_stability --historical-results-dir results/full_gpu --figures-dir assets

# 4. Regenerate Experiment G6 isolated residency report & Figure 21
vision-bench report --input results/baseline_stability_g6 --figures-dir assets

# 5. Re-run GPU suites on a CUDA GPU
vision-bench stability --config configs/baseline_stability_pilot.yaml    # ~2.5 min
vision-bench stability --config configs/baseline_stability.yaml          # ~24.5 min
vision-bench stability --config configs/residency_ablation_g6.yaml       # ~8.5 min
```
