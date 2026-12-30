# FP32 Baseline Stability Investigation & Controlled Re-evaluation (Experiment G)

This document presents the Phase 2 controlled investigation of the historical Experiment F FP32 baseline anomaly on **NVIDIA GeForce RTX 4060 Laptop GPU** (`run_id=20261230T034736Z_gbaselines_2415a4`, `git_commit=8b5c52caca739746316bf3ec3e742d3f9b2c94e1`, **`git_dirty=false`**, total wall time `1,472.5 s` = `24 min 32 s`). Historical artifacts in `results/full_gpu/` remain strictly untouched.

---

## 1. Executive Summary of Findings (Q1–Q7)

1. **The historical 43%–44% AMP-vs-Cast FP32 gap does NOT reproduce under controlled, order-balanced, telemetry-verified execution (Q1, Q3).**
   Across **3 independent OS subprocess sessions × 10 balanced randomized blocks (`n = 30` trials/condition)** on the exact same `ViT-B/16` (`B = 32`, `n = 250`, strict FP32, `TF32 = False`, `cal_fp = b277fe3e6eb387b5`, `eval_fp = 960833a24c33db1a`, ordered timing subset fingerprint `b5c2a9a9694fba17`), all seven conditions (`G0`–`G3`) agreed within **`-0.23%` to `+1.12%`**, with **zero statistically significant differences**, **`max_abs_logit_diff = 0.0` (`exact_bitwise_equal = True`)**, and **100% identical CUDA operators (`Jaccard = 1.0`, identical CUTLASS FP32 SDPA kernel)** under `torch.profiler`.
2. **Absolute latency and live NVML telemetry expose laptop power/thermal state transitions as a direct source of multi-regime latency shifts (Q2, Q4).**
   Under today's sustained `~70–75 W` (`~1,830–1,950 MHz`, `76–80 °C`) regime, strict FP32 `ViT-B/16` ran at **`1,589.5 ± 46.3 ms`** and `ResNet-50` at **`562.4 ± 19.9 ms`** (vs. historical Experiment F's `2,659–3,829 ms` on ViT-B/16 and `857–862 ms` on ResNet-50 — a `~1.5×–2.4×` cross-session power-envelope shift). Furthermore, during Stage D's `T1 + empty_cache` test (`t = 7`), live NVML telemetry captured a transient low-power excursion (**`34.6 W`, `1,373 MHz`, `gpu_idle + sw_power_cap + sw_thermal_slowdown`**) that spiked a single pass directly to **`3,954.4 ms`** — squarely reproducing the `~3,800–3,950 ms` historical AMP regime!
3. **Whole-pass CUDA Event (`T2`) and synchronized wall-clock (`T3`) agree to `+0.104 ms` (`0.006%`), while legacy per-trial `empty_cache()` introduces severe tail instability (Q5).**
   Across all 210 primary trials, same-pass `T3 - T2` averaged `+0.104 ms` (median `+0.094 ms`, P95 `+0.130 ms`). Legacy `T1 + empty_cache` suffered a `+264.6 ms` (`+16.58%`, `CV = 39.65%`) penalty due to the `3,954.4 ms` excursion (and `+39.8 ms` / `+2.54%` even in the spike-free Pilot).
4. **Controlled Adaptive Precision Re-evaluation Revises ViT-B/16 Speedup Downward from `2.71×` to `2.46×` (`2.465×`), While Confirming ResNet-50 (`2.13×` vs. `2.16×`) (Q6).**
   Under matched `BF16 AMP` (`τ = 0.02`, 3 independent sessions × 10 trials, `n = 250`):
   - **`ViT-B/16`**: Strict FP32 `1,612.1 ms` → Static BF16 `638.7 ms` (**`2.52×`**) → Adaptive `τ=0.02` `654.0 ms` (**`2.46×`**, exact `2.465×`, `+2.40%` vs. static, `0.80%` fallback, `0` flips/250). The historical `2.71×` figure was inflated by ~`+9.9%` due to the degraded historical FP32 baseline (`3,803.5 ms`).
   - **`ResNet-50`**: Strict FP32 `560.0 ms` → Static BF16 `235.3 ms` (**`2.38×`**) → Adaptive `τ=0.02` `263.2 ms` (**`2.13×`**, `+11.84%` vs. static, `3.60%` fallback, `0` flips/250 vs. `1` static flip). Closely corroborates historical `2.16×` (`-1.5%`).
5. **Stage G Performance Regression Detection passes 8/8 checks on ViT-B/16 and flags a real 17.1% laptop clock swing (`WARN`) on ResNet-50 (Q7).**

---

## 2. Controlled FP32 Reference Results (`ViT-B/16` & `ResNet-50`, `B = 32`, `n = 250`)

![FP32 Baseline Latency Across Precision Contexts](../assets/fig16_fp32_baseline_contexts.png)

### Primary Workload: `ViT-B/16`, `B = 32` (3 Independent Subprocess Sessions × 10 Trials = 30 Trials/Condition)

| Condition | N | Mean (ms) | Median (ms) | Std (ms) | CV (%) | IQR (ms) | P95 (ms) | 95% Bootstrap CI (ms) | Stratified Paired Δ vs. G0 (95% CI) | Sig? | Flagged Outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| `G0_standalone_fp32` | 30 | 1,589.54 | 1,570.68 | 46.25 | 2.91 | 69.54 | 1,686.69 | `[1,573.6, 1,607.0]` | Reference (`0.00%`) | — | 3 |
| `G1_amp_bf16_context` | 30 | 1,594.95 | 1,571.31 | 49.36 | 3.09 | 65.58 | 1,681.81 | `[1,578.8, 1,613.0]` | `+0.34%` `[-1.19%, +1.82%]` | No | 1 |
| `G1_amp_fp16_context` | 30 | 1,604.28 | 1,613.67 | 40.05 | 2.50 | 66.61 | 1,665.24 | `[1,590.0, 1,618.3]` | `+0.93%` `[-0.17%, +2.00%]` | No | 0 |
| `G2_cast_bf16_context` | 30 | 1,590.55 | 1,566.35 | 44.64 | 2.81 | 66.34 | 1,670.24 | `[1,575.0, 1,607.1]` | `+0.06%` `[-1.24%, +1.33%]` | No | 2 |
| `G2_cast_fp16_context` | 30 | 1,599.35 | 1,568.20 | 57.78 | 3.61 | 66.47 | 1,718.59 | `[1,580.3, 1,619.6]` | `+0.62%` `[-0.63%, +1.91%]` | No | 5 |
| `G3_residency_cast_copy` | 30 | 1,607.28 | 1,619.30 | 49.24 | 3.06 | 69.21 | 1,700.15 | `[1,589.9, 1,625.1]` | `+1.12%` `[-0.55%, +2.78%]` | No | 0 |
| `G3_residency_inert_tensor` | 30 | 1,585.86 | 1,568.69 | 35.38 | 2.23 | 57.77 | 1,644.63 | `[1,573.1, 1,598.6]` | `-0.23%` `[-1.57%, +1.13%]` | No | 0 |

- **Per-session `G0` means**: `session_0 = 1,576.12 ms`, `session_1 = 1,601.14 ms`, `session_2 = 1,591.37 ms` (between-session std `12.61 ms` vs. within-session std `46.69 ms`).
- **G5 Strict Single-Condition Process Isolation** (9 unique fresh OS PIDs, 5 trials × 3 sessions each): `G0 = 1,604.84 ± 52.51 ms`, `G1_amp_bf16 = 1,549.24 ± 28.75 ms`, `G2_cast_bf16 = 1,580.34 ± 43.92 ms` — zero AMP slowdown.
- **Control Model (`ResNet-50`, `B = 32`, 3 sessions × 10 trials)**: `G0 = 562.40 ± 19.90 ms`, `G1_amp_bf16 = 560.52 ms (-0.33%)`, `G1_amp_fp16 = 555.30 ms (-1.26%)`, `G2_cast_bf16 = 559.69 ms (-0.48%)`, `G2_cast_fp16 = 561.78 ms (-0.11%)`. All CIs straddle zero (`max_abs_logit_diff = 0.0`).
- **Extended Batch Sizes (`ViT-B/16`)**: `B=8` (`G0=1,628.5`, `G1=+0.02%`, `G2=+0.74%`), `B=16` (`G0=1,591.7`, `G1=-0.38%`, `G2=-0.01%`), `B=64` (`G0=1,632.4`, `G1=-1.03%`, `G2=-1.88%`).

![Aligned GPU Telemetry Timeline](../assets/fig17_gpu_telemetry_timeline.png)
![Cross-Session & Order Stability](../assets/fig18_order_and_cross_session.png)

---

## 3. Timing Methodology (Stage D), Workload History (G4) & Operator Profiling (Stage E)

![Timing Methodology Comparison](../assets/fig19_timing_methodology_comparison.png)

- **Stage D Timing Comparison (`ViT-B/16`, `B = 32`, 10 balanced trials)**:
  - Warmup first-call trajectory: `[1,824.0 ms, 1,549.8 ms]` (`+274 ms` cold first pass).
  - `T1_per_batch_sync`: `1,596.21 ± 34.25 ms` (tail batch `162.5 ms`).
  - `T1_per_batch_sync_empty_cache` (Exp F legacy): `1,860.85 ± 737.90 ms` (`+264.6 ms` / `+16.58%` mean; includes real `3,954.4 ms` excursion at `34.6 W`, `1,373 MHz`, `gpu_idle + sw_power_cap + sw_thermal_slowdown`).
  - `T2_whole_pass_cuda_event`: `1,615.60 ± 43.53 ms`; `T3_sync_wall_clock`: `1,614.77 ± 89.06 ms`; `H2D_end_to_end_T2`: `1,640.01 ± 54.07 ms` (`+24.4 ms` / `+1.51%` vs. pre-staged).
  - **Same-pass `T3 - T2` (`n = 210` primary trials)**: mean `+0.104 ms`, median `+0.094 ms`, P95 `+0.130 ms` — confirming CUDA Events and synchronized `perf_counter` are consistent to `< 0.01%`.
- **G4 Workload History & Forward/Reverse Order**:
  - `G4_pure_fp32_seq = 1,597.3 ± 46.9 ms`, `G4_amp_then_fp32 = 1,661.5 ± 52.6 ms`, `G4_cast_then_fp32 = 1,627.7 ± 63.7 ms`.
  - Forward Exp F order (`fp16_amp → bf16_amp → fp16_cast → bf16_cast`): `fp32_only` averaged `1,654.8 / 1,756.0 / 1,646.7 / 1,619.3 ms` (`bf16_amp` included a single `2,163.6 ms` spike at `54.3 W`).
  - Reverse Exp F order (`bf16_cast → fp16_cast → bf16_amp → fp16_amp`): `fp32_only` averaged `1,623.7 / 1,651.9 / 1,710.1 / 1,635.7 ms`.
- **Stage E `torch.profiler` Operator Verification (1 pass `[32, 3, 224, 224]`, separated from timed runs)**:
  - `G0_standalone_fp32`, `G1_amp_bf16_context`, and `G2_cast_bf16_context` execute the exact same CUTLASS FP32 SDPA kernel (`fmha_cutlassF_f32_aligned_64x64_rf_sm80`, `~49–53 ms`), GEMM kernels (`~304–336 ms`), and Top-10 operator set (`Jaccard = 1.0`, `1,798–1,800` op calls).
  - `static_bf16_amp` switches cleanly to CUTLASS BF16 SDPA (`fmha_cutlassF_bf16_aligned_64x64_rf_sm80`, `6.6 ms`, `7.4×` faster attention) and BF16 Tensor Core GEMMs (`88.4 ms`), while spending `25.0 ms` in `cast_copy` (autocast weight/activation conversion).

---

## 4. Exploratory Regression & Causal Boundaries

- In exploratory OLS across `n = 210` primary trials (`R² = 0.232`, `adj R² = 0.181`, residual SD `42.1 ms`), **none** of the 6 FP32 context indicators (`G1`–`G3`) are statistically significant (`p = 0.13–0.82`), whereas `power_draw_w` (`t = +4.88, p = 2.15e-6`) and `sm_clock_mhz` (`t = +3.97, p = 1.0e-4`) exhibit strong descriptive associations. Within-session execution position shows mild warming drift (`Spearman ρ = +0.146, p = 0.035, +0.33 ms/step`).
- **Causal Boundary**: Telemetry covariates are dynamic post-treatment / co-determined states during thermal pulses, so OLS coefficients are strictly associational. Moreover, because historical Experiment F (`2026-12-29`) lacked telemetry logs, we cannot retrospectively determine the exact mix of laptop thermal/power-envelope shifting vs. background GPU/OS paging (`1.75 GiB` available RAM) behind its `~3,800 ms` plateau — only that controlled experiments decisively rule out intrinsic AMP vs. Cast FP32 kernel/context differences and reproduce `~3,950 ms` latency under live `34.6 W` power-cap events.

---

## 5. Controlled Adaptive Precision Re-evaluation (`BF16 AMP`, `τ = 0.02`, `B = 32`, 3 Sessions)

![Controlled Re-evaluation of Adaptive Precision](../assets/fig20_adaptive_controlled_reeval.png)

*Strict Scope Boundary*: Metrics below measure online execution on the **250-image held-out timing subset** (`timing_subset_fingerprint = b5c2a9a9694fba17`). Full held-out offline reliability (`n = 2,747`) remains separately documented in [docs/adaptive_precision.md](adaptive_precision.md).

| Model (`B=32`, 3 Sessions × 10 Trials) | Strict FP32 (ms, 95% CI) | Static BF16 AMP (ms, Speedup) | Adaptive BF16 AMP τ=0.02 (ms, Speedup) | Overhead vs. Static | Online FB (`n=250`) | Flips vs. FP32 (`n=250`) | GT Acc (`n=250`) | Historical Exp F Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ViT-B/16** | `1,612.1` `[1,596.9, 1,628.0]` | `638.7` (**`2.52×`**) | `654.0` (**`2.46×`**) | `+15.3 ms` (`+2.40%`) | `0.80%` (2/250) | `0` (Static: `0`) | `90.40%` (all 3) | `2.71×` *(inflated by degraded historical FP32)* |
| **ResNet-50** | `560.0` `[554.2, 566.2]` | `235.3` (**`2.38×`**) | `263.2` (**`2.13×`**) | `+27.9 ms` (`+11.84%`) | `3.60%` (9/250) | `0` (Static: `1`) | `88.00%` (Static: `87.60%`) | `2.16×` *(consistent within -1.5%)* |

---

## 6. Reproducibility Commands

```bash
# 1. Verify committed Experiment G artifacts (read-only, stdlib-only)
vision-bench provenance --input results/baseline_stability

# 2. Regenerate Markdown report & Figures 16-20 from raw verified artifacts
vision-bench report --input results/baseline_stability --figures-dir assets

# 3. Re-run GPU pilot (~2.5 min) or full 3-session Main study (~24 min) on a CUDA GPU
vision-bench stability --config configs/baseline_stability_pilot.yaml
vision-bench stability --config configs/baseline_stability.yaml
```
