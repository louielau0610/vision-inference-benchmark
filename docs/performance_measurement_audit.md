# Performance Measurement Audit — Historical Experiment F FP32 Baseline Investigation

This document records the Stage A code-level and raw-artifact audit conducted prior to designing GPU telemetry and controlled stability experiments (Phase 2). All historical statistics below were independently recomputed directly from the committed read-only artifact `results/full_gpu/exp_f_adaptive_precision.json` (`run_id=20261229T154007Z_fadaptivep_38d55e`, `git_commit=7c09f3c40982`, `git_dirty=true`) and `results/full_gpu/exp_a_batch_scaling.json`. No historical artifacts were modified.

---

## 1. Independent Recomputation of Historical Experiment F Baselines

### Historical Execution Environment (from `runs/20261229T154007Z_fadaptivep_38d55e/environment.json` & `provenance.json`)
- **Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8,187.5 MiB VRAM, 24 SMs, Ada Lovelace SM 8.9), Intel Core i7-14700HX, 15.71 GiB RAM (**1.75 GiB available at launch**)
- **Software**: Windows 11 (`10.0.26300-SP0`), Python `3.12.3`, PyTorch `2.14.1+cu126`, Torchvision `0.29.1+cu126`, CUDA `12.6`, cuDNN `91002`, Driver `617.14`
- **Total Run Duration**: `2026-12-29T15:40:07Z` to `2026-12-29T17:04:45Z` (**84 minutes 38 seconds** continuous single-process execution)
- **Dataset Split**: Imagenette2-320 validation (`n = 3,925`, `seed = 42`), `n_cal = 1,178` (`cal_fingerprint = b277fe3e6eb387b5`), `n_eval = 2,747` (`eval_fingerprint = 960833a24c33db1a`), online timing subset `n = 250` (`B = 32` -> 8 batches: `7 × 32 + 26`).

### Primary Anomaly — `ViT-B/16` (`B = 32`, `n = 250`, Strict FP32, `TF32 = False`, `K = 10` trials)

| Low-Precision Context (Outer-Loop Order) | `fp32_only` Mean (ms) | `fp32_only` Std (ms) | CV (%) | `static_low` Mean ± Std (ms) | Peak Alloc / Res (MiB) | Model Copy (+MiB) | Raw 10 Trial Totals for `fp32_only` (ms) |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. `fp16_amp` | **3,828.6085** | **206.1722** | 5.39% | 1,377.5 ± 131.3 | 1,053.2 / 1,228.0 | 0.0 | `[4135.6, 3782.2, 3821.2, 3640.5, 4148.1, 3528.8, 3738.3, 3861.5, 3971.7, 3658.2]` |
| 2. `bf16_amp` | **3,803.5141** | **194.1050** | 5.10% | 1,383.1 ± 131.3 | 1,053.8 / 1,206.0 | 0.0 | `[3685.3, 3567.7, 3879.7, 3840.4, 4074.6, 3658.9, 4183.4, 3716.3, 3705.0, 3723.9]` |
| 3. `fp16_cast` | **2,658.9285** | **1.7573** | 0.07% | 855.3 ± 1.9 | 1,235.6 / 1,510.0 | 181.2 | `[2657.5, 2661.9, 2658.5, 2657.8, 2659.2, 2660.7, 2659.6, 2660.6, 2656.7, 2656.8]` |
| 4. `bf16_cast` | **2,663.0721** | **5.3236** | 0.20% | 858.2 ± 2.6 | 1,235.6 / 1,510.0 | 181.2 | `[2662.3, 2658.8, 2658.2, 2662.6, 2666.0, 2659.5, 2665.2, 2676.3, 2659.8, 2661.9]` |

- Every stored mean and sample standard deviation (`ddof=1`) matches independent recomputation from `raw_trial_total_ms` to full floating-point precision.
- Notice two additional anomalies in the same raw records:
  1. **Within-block regime step transitions**:
     - `vit_b_16 / fp16_amp / B=16`: trials 0–6 ran at `2,708–2,976 ms`, then jumped mid-block at trials 7–9 to `[3185.9, 4424.6, 4103.3]` ms (followed by `breakdown = 4,101.4 ms`).
     - `vit_b_16 / fp16_cast / B=8`: trials 0–6 ran at `2,880–3,180 ms`, then dropped mid-block at trials 7–9 to `[2733.5, 2744.6, 2744.0]` ms, after which every subsequent `fp16_cast` (`B=16, 32, 64`) and `bf16_cast` (`B=1..64`) stayed locked near `~2,660 ms` with `CV = 0.06%–0.21%`.
  2. **Co-movement of `static_low` and cross-experiment discrepancy**:
     - During `fp16_amp`/`bf16_amp`, `static_low` also ran `1.61×` slower (`1,377.5–1,383.1 ms`, `std = 131 ms`) than `fp16_cast`/`bf16_cast` (`855.3–858.2 ms`, `std = 1.9–2.6 ms`).
     - In historical Experiment A (`exp_a_batch_scaling.json`, `allow_tf32=False`), `ViT-B/16 fp32 B=32` averaged `267.29 ms/batch` (`[262.1, 266.1, 292.8, 250.7, 264.7]` ms), equivalent to **`~2,083 ms` per 250 images** — faster than even the `2,659 ms` cast-context baseline in Experiment F!

### Control Models (`B = 32`, `n = 250`, Strict FP32)
- **`ResNet-50` (`B = 32`)**: `fp16_amp = 859.6974 ± 14.01 ms`, `bf16_amp = 862.0753 ± 5.98 ms`, `fp16_cast = 857.0515 ± 6.11 ms`, `bf16_cast = 857.2378 ± 8.60 ms` (range `0.59%`, CV `0.69%–1.63%`). At `B = 1` (`n = 80`), ResNet-50 showed larger spread (`807.0–951.2 ms`, CV up to `13.81%`).
- **`MobileNetV3-Large` (`B = 32`)**: `fp16_amp = 220.91 ± 21.23 ms`, `bf16_amp = 235.36 ± 23.80 ms`, `fp16_cast = 240.41 ± 29.67 ms`, `bf16_cast = 233.55 ± 21.64 ms` (high CV `9.27%–12.34%` across all contexts; launch-bound at small/medium batches).

---

## 2. Sixteen-Point Code-Level Measurement Audit

| # | Audit Item | Audited Code Location | Finding |
|---|---|---|---|
| 1 | **FP32 master model mutation** | `exp_f_adaptive.py:163-250`, `pytorch_eager.py:76-94`, `engine.py:96-112` | `PyTorchEagerBackend.prepare()` moves `loaded.model` in-place to CUDA FP32 without deep copy for `fp32`/`fp16_amp`/`bf16_amp`; `AdaptivePrecisionEngine.__init__()` always creates `self.fp32_model = copy.deepcopy(loaded_model.model).eval().to(device, float32)`. No weight mutation occurs, but `loaded.model` remains resident on CUDA (`+330 MiB` for ViT-B/16) across all 4 `low_prec` iterations. |
| 2 | **AMP vs. Cast copy & lifecycle** | `engine.py:103-119`, `exp_f_adaptive.py:642` | In AMP modes `self.low_model` aliases `self.fp32_model` (`+0.0 MiB` extra). In Cast modes `self.low_model` is a separate FP16/BF16 deep copy (`+181.2 MiB` for ViT-B/16). `engine.cleanup()` drops both references and calls `torch.cuda.empty_cache()` at the end of each `low_prec`. |
| 3 | **Input tensor properties** | `exp_f_adaptive.py:177, 483-485`, `engine.py:134` | `full_x_cpu` is contiguous NCHW `float32` (`[3925, 3, 224, 224]`, ~2.36 GiB RAM). Pre-staged `batches_dev` are contiguous CUDA `float32` tensors (`7 × [32,3,224,224] + 1 × [26,3,224,224]`). `x.to(dtype=torch.float32)` is a no-op. |
| 4 | **Parameter & buffer dtypes** | `engine.py:98-102` | All `fp32_model` parameters and buffers are converted to `torch.float32` with `requires_grad_(False)`. Cast `low_model` parameters are `float16` or `bfloat16`. |
| 5 | **`eval`, `inference_mode`, `autocast` scope** | `engine.py:132-167` | Both `infer_batch` and `run_batches_timed` use `@torch.inference_mode()`. `_forward_fp32` wraps execution in `with torch.amp.autocast(device_type="cuda", enabled=False):`. In AMP modes, `static_low` and `adaptive` use `torch.amp.autocast(device_type="cuda", dtype=..., cache_enabled=True)` (default) on the **same** `fp32_model` weight tensors interleaved with `fp32_only`. |
| 6 | **TF32 & matmul precision** | `runner.py:149`, `exp_f_adaptive.py:149, 200, 237`, `timing.py:55-68` | `collect_environment_info()` runs **before** `run_experiment_f()` invokes `configure_tf32(False)`, so `environment.json` logged PyTorch's default `tf32_cudnn_allowed: true`, while `run_experiment_f()` enforced `allow_tf32=False` and `set_float32_matmul_precision("highest")` before every model/precision pass. |
| 7 | **CUDA stream & sync boundaries** | `engine.py:322-375` | Default CUDA stream. `run_batches_timed` calls `torch.cuda.synchronize(device)` before the loop, **after every single batch inside the loop** (8 syncs at `B=32`, 80 at `B=1`), and once more after the loop. |
| 8 | **CUDA Event lifecycle** | `engine.py:345-353` | Allocates fresh `torch.cuda.Event(enable_timing=True)` pairs per batch, records `e0`, runs `infer_batch`, records `e1`, calls `torch.cuda.synchronize(device)`, and sums `e0.elapsed_time(e1)` as `total_ms`. |
| 9 | **Per-batch synchronization overhead** | `engine.py:345-353` | Per-batch synchronization drains the GPU command queue 8 times per pass at `B=32` (preventing cross-batch kernel overlap) and adds host-side scheduling round-trip sensitivity. |
| 10 | **GPU→CPU logits copy on `t_idx == 0`** | `exp_f_adaptive.py:505-511`, `engine.py:372-373` | On `t_idx == 0`, `return_logits=True` triggers synchronous `.cpu().numpy()` after each batch's `e1` event (outside the `e0..e1` bracket, but still inside the batch loop between consecutive batches). Inspecting historical trial 0 vs. trials 1–9 does **not** show trial 0 systematically explaining the 43% AMP vs. Cast gap. |
| 11 | **Warmup adequacy** | `configs/adaptive.yaml:39`, `exp_f_adaptive.py:489-492` | `timing_warmup_trials = 1` runs only a single pass per policy before 10 timed trials — too short to reach thermal/power equilibrium on a laptop GPU, while 84.6 minutes of sustained execution spans multiple thermal/power regimes. |
| 12 | **Model loading, freeing, allocator** | `exp_f_adaptive.py:456-649` | `AdaptivePrecisionEngine` is rebuilt per `low_prec`, and `batches_dev` is rebuilt per `bs` with `torch.cuda.empty_cache()` between batch sizes. |
| 13 | **`empty_cache` & `gc.collect()` per trial** | `exp_f_adaptive.py:504`, `timing.py:78-86` | **Confirmed overhead/perturbation**: `reset_peak_memory(device)` is called before **every single policy execution in every trial** (`60` times per `(model, low_prec, bs)` block) and runs BOTH `gc.collect()` and `torch.cuda.empty_cache()`, repeatedly purging PyTorch's CUDA caching allocator right before timed inference. |
| 14 | **Fixed outer-loop ordering confounder** | `exp_f_adaptive.py:162, 222, 476` | **Confirmed major confounder**: Outer loops (`models`, `low_precisions=[fp16_amp, bf16_amp, fp16_cast, bf16_cast]`, `timing_batch_sizes=[1,8,16,32,64]`) execute in fixed sequential order. Randomized interleaving occurs **only** among the 6 policies within one `(model, low_prec, bs)` block. Therefore AMP vs. Cast is 100% confounded with wall-clock time, thermal/power state, and OS/background GPU state. |
| 15 | **Incomplete tail batch handling** | `exp_f_adaptive.py:483-485` | All contexts process the exact same 8 batches (`7 × 32 + 26`). However, individual per-batch latencies (`b0..b7`, including tail batch `26`) were pooled into summary quantiles and discarded. |
| 16 | **Recorded vs. missing trial metadata** | `exp_f_adaptive.py:509-528, 591-635` | Recorded: 10 scalar pass totals, pooled batch quantiles, max VRAM, single-pass stage breakdown. **Missing**: exact per-trial shuffle order, per-trial monotonic/UTC timestamps, per-batch latency vectors, whole-pass CUDA Event vs. wall-clock timing, hardware telemetry (SM/mem clocks, power, temperature, P-state, throttle reasons), host CPU/RAM load (`1.75 GiB` free RAM at start), and ordered 250-image timing-subset fingerprint. |

---

## 3. Classification of Findings

### Confirmed Observations
1. In historical `exp_f_adaptive_precision.json`, `ViT-B/16` (`B = 32`, `n = 250`, strict FP32) averaged `3,828.61 ± 206.17 ms` (`fp16_amp`) and `3,803.51 ± 194.11 ms` (`bf16_amp`) versus `2,658.93 ± 1.76 ms` (`fp16_cast`) and `2,663.07 ± 5.32 ms` (`bf16_cast`) — a **43%–44% mean gap** and **36×–117× standard-deviation gap** — while `ResNet-50` (`B = 32`) stayed within `857.1–862.1 ms` (`0.59%`).
2. During the same `ViT-B/16` AMP blocks, `static_low` simultaneously ran `1.61×` slower (`1,377.5–1,383.1 ms`, `std = 131 ms`) than during Cast blocks (`855.3–858.2 ms`, `std = 1.9–2.6 ms`).
3. Sharp mid-block regime transitions occurred inside `fp16_amp B=16` (`2,708 -> 4,425 ms`) and `fp16_cast B=8` (`3,180 -> 2,734 ms`).
4. `exp_f_adaptive.py` ran for `84.6` minutes in fixed outer-loop order (`fp16_amp -> bf16_amp -> fp16_cast -> bf16_cast`), calling `gc.collect()` + `torch.cuda.empty_cache()` before every policy pass and synchronizing CUDA on every batch.
5. Host available RAM was only `1.75 GiB` at launch while `full_x_cpu` allocated ~`2.36 GiB` of decoded float32 images in host memory.

### Potential Confounders
1. **Dynamic laptop GPU state drift (thermal / power cap / clock / P-state / background GPU load)** confounded with fixed `AMP -> Cast` outer-loop execution order.
2. **Per-trial `torch.cuda.empty_cache()` + `gc.collect()`** and **per-batch `torch.cuda.synchronize()`** adding allocator/dispatch variability.
3. **`torch.amp.autocast(enabled=False)` vs. standalone FP32** and interleaved `autocast(enabled=True)` weight-caching on shared FP32 parameters in AMP contexts.
4. **Dual-model VRAM residency (`+181.2 MiB` cast copy + `+330 MiB` `loaded.model`)** altering CUDA caching allocator fragmentation or memory placement.
5. **Host memory pressure (`1.75 GiB` available RAM)** causing OS paging during CPU-side dispatch or Python loop execution.

### Testable Hypotheses (Evaluated in Experiment G)
- **H1 (Device-state / Order Confounding)**: The 43%–44% gap and mid-block transitions are driven by laptop GPU clock/power/thermal state changes or execution-order drift rather than an intrinsic AMP vs. Cast FP32 kernel difference.
- **H2 (AMP Context / Autocast Interaction)**: Executing `fp32_only` inside `AdaptivePrecisionEngine` with an AMP context (or after interleaved `autocast(True)` passes) alters operator dispatch, SDPA backend, or runtime overhead relative to standalone FP32 or Cast contexts.
- **H3 (Model Residency / Allocator Effect)**: Holding an extra low-precision model copy or equivalent VRAM footprint alters FP32 baseline latency.
- **H4 (Timing & Sync Methodology)**: Per-batch `torch.cuda.synchronize()` + per-trial `empty_cache()` introduces measurable divergence between `T1` (per-batch CUDA Events), `T2` (whole-pass CUDA Events), and `T3` (synchronized wall-clock `perf_counter`), and explains part or all of the gap between Experiment A (`~2,083 ms` equiv) and Experiment F (`~2,659 ms`).

### Unresolved Questions Prior to Experiment G
1. On this RTX 4060 Laptop GPU, can the `~3,800 ms` vs. `~2,660 ms` ViT-B/16 FP32 difference be reproduced under randomized, order-balanced, process-isolated conditions?
2. What is the true steady-state strict-FP32 latency of `ViT-B/16` (`B = 32`, `n = 250`) and its accompanying SM clock, power draw, temperature, and throttle bitmask?
3. Why did Experiment A (`267.3 ms/batch` -> `~2,083 ms` equiv) run faster than Experiment F's tightest Cast-context FP32 (`2,658.9 ms`, `CV = 0.07%`)?
4. Under a controlled, telemetry-verified FP32 baseline, do the historical `2.71×` (`ViT-B/16`) and `2.16×` (`ResNet-50`) adaptive BF16 AMP speedups hold, increase, or shrink?
