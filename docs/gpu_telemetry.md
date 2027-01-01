# Read-Only GPU & Host Telemetry Infrastructure

`vision_bench.telemetry` provides optional, low-overhead, strictly read-only GPU and host telemetry aligned to inference trial windows by monotonic clock timestamps (`time.perf_counter()`).

---

## 1. Architecture & Backends

- **Primary Backend (`NVMLTelemetryBackend`)**: Uses official NVIDIA Management Library bindings (`nvidia-ml-py` / `pynvml`, optional extra `pip install -e ".[telemetry]"`). Polls read-only NVML queries directly in memory from a dedicated daemon background thread (default `interval_ms = 100.0`, ~10 Hz).
- **Fallback Backend (`NvidiaSmiTelemetryBackend`)**: Launches a single persistent streaming `nvidia-smi --query-gpu=... --format=csv,noheader,nounits --loop-ms=<interval>` process when `pynvml` is unavailable. It **never** spawns per-batch subprocesses on the timed inference path.
- **CPU / CI Mock Backend (`MockTelemetryBackend`)**: Deterministic GPU-free backend supporting injectable unsupported fields, transient poll errors, clock drops, and lifecycle checks (`tests/test_telemetry.py`).
- **Safety Guarantee**: Strictly read-only. Never modifies power limits, GPU clocks, fan curves, BIOS, drivers, or thermal limits. Cleanly supports repeated `start()`/`stop()` cycles within a process and guaranteed teardown on exceptions via context manager and `atexit`.

---

## 2. Field Support Matrix on NVIDIA GeForce RTX 4060 Laptop GPU

Measured directly during `results/baseline_stability/` (`run_id=20261230T034736Z_gbaselines_2415a4`) and `results/baseline_stability_g6/` (`run_id=20261230T055613Z_g6isolated_ec31c3`, Windows 11, Driver `617.14`, CUDA `12.6`, `nvidia-ml-py 13.620.70`):

| Field | Status | Observed Range / Value | Notes |
|---|---|---|---|
| `gpu_uuid`, `device_name` | Supported | `GPU-6a070826-dce9-85e5-7a23-efad093d6dcd` | Static per-session identity |
| `sm_clock_mhz`, `graphics_clock_mhz` | Supported | `690 – 2,640 MHz` | Dynamic Ada Lovelace laptop boost & throttling |
| `memory_clock_mhz` | Supported | `8,011 – 8,201 MHz` | GDDR6 clock |
| `gpu_utilization_pct`, `memory_utilization_pct` | Supported | `0 – 100 %` | Macro NVML utilization sample |
| `temperature_c` | Supported | `43 – 80 °C` | Thermal throttling onset near `76–80 °C` |
| `power_draw_w` | Supported | `14 – 100 W` (`~70–78 W` sustained; `34.6 W` during power-cap dip) | Instantaneous board power |
| **`power_limit_w`** | **Unsupported (`null`)** | **`null`** | **`NVMLError_NotSupported: Not Supported`** on mobile GPU; recorded as `null`, never fabricated as `0` |
| `enforced_power_limit_w` | Supported | `~60.7 – 140.0 W` (`~132.3 W` steady) | Separate read-only NVML field (`nvmlDeviceGetEnforcedPowerLimit`) |
| `pstate` | Supported | `P0` (transient `P3` during `t=7` dip) | Active performance state |
| `clock_event_reasons` | Supported | `sw_thermal_slowdown`, `hw_thermal_slowdown`, `hw_slowdown`, `sw_power_cap`, `gpu_idle` | Decoded official NVML bitmask |
| `vram_used_mb`, `vram_free_mb`, `vram_total_mb` | Supported | Total `8,188 MiB` | Global device VRAM |
| `torch_allocated_mb`, `torch_reserved_mb`, `torch_peak_allocated_mb` | Supported | `722–899 MiB` isolated; `3,409 MiB` co-resident | PyTorch allocator counters (non-synchronizing) |
| `host_cpu_utilization_pct`, `host_ram_available_gb` | Supported | via `psutil` | Non-blocking host load telemetry |

---

## 3. Window Coverage Depth, Completeness Audit & Raw Preservation

- **Presence vs. Coverage Depth**: `slice_telemetry_window()` (and `TelemetryCollector.slice_window()`) explicitly separates simple sample presence (`has_in_window_sample` / `coverage_ok`) from actual coverage depth:
  - `expected_samples` (`duration_ms / interval_ms`),
  - `sample_coverage_ratio` (`min(1.0, num_samples / expected_samples)`),
  - `temporal_span_coverage_ratio` (`(last_ts - first_ts) / duration_s`),
  - `max_internal_gap_ms` and `coverage_quality` (`full`, `partial`, `nearest_fallback_only`, `missing`).
- **Canonical Window Boundary & Post-Stop Finalization**:
  - All online previews, post-stop trial window computations, and offline read-only audits share a single canonical closed-interval rule (`TELEMETRY_WINDOW_BOUNDARY = "closed_interval_monotonic_ts"`): `start_mono <= monotonic_ts <= end_mono`.
  - Because `NVMLTelemetryBackend.poll()` records `monotonic_ts` before ~1–3 ms of NVML/psutil C calls, slicing online immediately at `end_mono` can miss an in-flight sample whose timestamp lies inside `[start_mono, end_mono]` but whose append completes slightly after online slicing.
  - All benchmark runners therefore call `collector.stop()` (joining the background polling thread completely) followed by `collector.finalize_trial_windows(trials)` to recompute every trial's telemetry summary from the final immutable sample list (`finalize_trial_windows()` raises `RuntimeError` if invoked while still running or after a stop timeout).
  - **Stop-Timeout Safety**: Each `start()` allocates an isolated per-session buffer and `stop_event`. If `thread.join(timeout=...)` returns while the background thread is still blocked inside `backend.poll()`, `stop()` skips the final boundary sample, does **not** concurrently close the shared backend (handing off single-owner `backend.close()` atomically to the background thread's `finally` block once `poll()` unwinds), freezes/discards late samples so the incomplete snapshot never silently mutates, marks `stop_timed_out=True` / `stop_status="stop_timeout_thread_alive"` / `data_complete=False`, blocks `finalize_trial_windows()`, and refuses `start()` until the prior thread exits so old threads can never contaminate subsequent sessions.
  - Read-only `audit_trial_telemetry_alignment()` verifies stored trial summaries against raw samples without mutating files. On preserved historical artifacts (unmodified), read-only auditing confirms **`0 / 360`** mismatches in `results/baseline_stability/` primary + control sessions and **`1 / 60`** mismatch in `results/baseline_stability_g6/` (`g6_block_0_R1_fp32_plus_fp16_model_copy`, `trial_index = 2`: `16` online vs. `17` post-stop realigned samples, with sample #17 timestamped `0.4389 ms` before `end_mono`).
- **Session Completeness Diagnostics (`audit_telemetry_completeness`)**: Reports `expected_sample_count`, `actual_sample_count`, `effective_sampling_hz`, `max_gap_ms`, `window_presence_ratio`, `mean_sample_coverage_ratio`, `mean_temporal_span_coverage_ratio`, `nearest_fallback_usage_count`, and `unavailable_hardware_fields`.
- **Raw Telemetry Preservation Scope**:
  - **New experiments (including `results/baseline_stability_g6/`)**: Persist full point-by-point raw telemetry samples across **all** enabled phases (`primary_sessions`, `control_sessions`, `process_isolation`, `timing_methodology`, `workload_history`, `isolated_residency`, and `adaptive_reevaluation`), traceable by `run_id`, `session_id`, `condition`, `trial_index`, and `monotonic_ts`. In `results/baseline_stability_g6/exp_g6_telemetry_samples.json`, all **12** isolated processes preserved **2,517** raw 100 ms samples (`99.0%–100.0%` of expected sample count, `window_presence_ratio = 1.0`, `mean_sample_coverage_ratio = 0.976–1.000`, `mean_temporal_span_coverage_ratio = 0.927–0.957`).
  - **Historical `results/baseline_stability/` (`run_id=20261230T034736Z_gbaselines_2415a4`)**: Saved raw point-by-point samples for `primary_sessions` (`1,481 / 1,469 / 1,471` samples at `10.01 Hz`, `0` gaps > 2×, `0` poll errors, `100.0%` trial window presence across 210 trials) and `control_sessions`. For its secondary phases (`timing_methodology`, `workload_history`, `process_isolation`, `adaptive_reevaluation`), **raw point-by-point telemetry is unavailable** — per-trial window summaries are preserved verbatim and no missing raw points are fabricated or interpolated.

---

## 4. Measured Telemetry Overhead (Consistent Ratio-of-Means Estimator)

To ensure estimator consistency, `measure_telemetry_overhead()` computes both the point estimate and its paired bootstrap 95% confidence interval using the **same ratio-of-means functional**:
`mean(enabled_ms) / mean(disabled_ms) - 1`, jointly resampling paired `(enabled_i, disabled_i)` trials with replacement.

### Offline Recomputed Main Overhead Audit (`results/baseline_stability/`, `ViT-B/16`, `B = 32`, `n = 250`, NVML `100 ms`, `10` randomized pairs)
- Disabled mean: `1,520.19 ± 67.22 ms` | Enabled mean: `1,533.62 ± 36.98 ms` (`10.80 Hz`, `166` samples)
- Paired absolute difference: **`+13.43 ms`** (95% paired bootstrap CI `[-25.30, +50.36] ms`)
- **Unified ratio-of-means relative overhead**: **`+0.883%`**, 95% paired bootstrap CI **`[-1.72%, +3.37%]`** *(replaces the earlier mixed mean-of-ratios CI `[-1.55%, +3.46%]` using the exact same preserved raw pairs)*
- **Interpretation**: NVML polling at `100 ms` shows a small positive point estimate (`+0.88%`) whose 95% CI straddles zero on a dynamic-boost laptop GPU.

---

## 5. Temporal Resolution Caveat

Hardware telemetry sampled at `~10 Hz` captures **macroscopic trial-window device state** (sustained clocks, power envelope, thermal throttling regimes, and P-states). It must **never** be interpreted as the instantaneous hardware state of an individual sub-millisecond CUDA kernel. Experiment G6 directly illustrates this boundary: 10 of 12 isolated processes logged NVML `hw_thermal_slowdown` at `76.8–78.3 °C` alongside `1,727–2,304 ms` latency dispersion even though `100 ms`-averaged SM clocks read `1,950–2,146 MHz` — indicating sub-100 ms hardware throttle pulsing below macro sampling resolution.
