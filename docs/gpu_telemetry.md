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

Measured directly during `results/baseline_stability/` (`run_id=20261230T034736Z_gbaselines_2415a4`, Windows 11, Driver `617.14`, CUDA `12.6`, `nvidia-ml-py 13.620.70`):

| Field | Status | Observed Range / Value | Notes |
|---|---|---|---|
| `gpu_uuid`, `device_name` | Supported | `GPU-6a070826-dce9-85e5-7a23-efad093d6dcd` | Static per-session identity |
| `sm_clock_mhz`, `graphics_clock_mhz` | Supported | `1,373 – 2,640 MHz` | Dynamic Ada Lovelace laptop boost |
| `memory_clock_mhz` | Supported | `8,201 MHz` | GDDR6 clock |
| `gpu_utilization_pct`, `memory_utilization_pct` | Supported | `0 – 100 %` | Macro NVML utilization sample |
| `temperature_c` | Supported | `43 – 80 °C` | Thermal throttling onset near `76–80 °C` |
| `power_draw_w` | Supported | `14 – 100 W` (`~70–75 W` sustained; `34.6 W` during power-cap dip) | Instantaneous board power |
| **`power_limit_w`** | **Unsupported (`null`)** | **`null`** | **`NVMLError_NotSupported: Not Supported`** on mobile GPU; recorded as `null`, never fabricated as `0` |
| `enforced_power_limit_w` | Supported | `~132.3 W` | Separate read-only NVML field (`nvmlDeviceGetEnforcedPowerLimit`) |
| `pstate` | Supported | `P0` | Active performance state |
| `clock_event_reasons` | Supported | `sw_thermal_slowdown`, `hw_thermal_slowdown`, `hw_slowdown`, `sw_power_cap`, `gpu_idle` | Decoded official NVML bitmask |
| `vram_used_mb`, `vram_free_mb`, `vram_total_mb` | Supported | Total `8,188 MiB` | Global device VRAM |
| `torch_allocated_mb`, `torch_reserved_mb`, `torch_peak_allocated_mb` | Supported | `~1,053–1,510 MiB` (ViT-B/16 B=32) | PyTorch allocator counters (non-synchronizing) |
| `host_cpu_utilization_pct`, `host_ram_available_gb` | Supported | via `psutil` | Non-blocking host load telemetry |

---

## 3. Achieved Sampling Rate & Measured Telemetry Overhead

### Sampling Fidelity Across Three Independent Main Sessions (`requested = 100 ms`)
- `session_0`: `1,481` samples, `10.01 Hz`, mean interval `99.95 ms`, P95 `109.50 ms`, max gap `117.5 ms`, `0` gaps > 2×, `0` poll errors.
- `session_1`: `1,469` samples, `10.01 Hz`, mean interval `99.97 ms`, P95 `109.42 ms`, max gap `111.6 ms`, `0` gaps > 2×, `0` poll errors.
- `session_2`: `1,471` samples, `10.01 Hz`, mean interval `99.97 ms`, P95 `109.59 ms`, max gap `111.4 ms`, `0` gaps > 2×, `0` poll errors.
- **Trial Window Coverage**: `100.0%` (`210/210` primary trials had ≥ 1 in-window telemetry sample).

### Randomized Paired Telemetry Overhead Audit (`ViT-B/16`, `B = 32`, `n = 250`, NVML `100 ms`)
- **Pilot (`5` randomized pairs)**: Disabled `1,515.7 ms` vs. Enabled `1,520.3 ms` -> **`+0.302%`** (`+4.57 ms`, 95% CI `[-2.66%, +2.74%]`, `10.9 Hz`).
- **Main (`10` randomized pairs)**: Disabled `1,520.2 ± 67.2 ms` vs. Enabled `1,533.6 ± 37.0 ms` -> **`+0.883%`** (`+13.43 ms`, paired 95% CI `[-25.30, +50.36] ms`, relative 95% CI `[-1.55%, +3.46%]`, `10.8 Hz`, `166` samples).
- **Interpretation**: NVML polling at `100 ms` shows a small positive point estimate (`~0.3%–0.9%`) whose 95% CI straddles zero on a thermal-throttling laptop GPU, and is an order of magnitude smaller than the `43%–44%` historical FP32 anomaly under investigation.

---

## 4. Temporal Resolution Caveat

Hardware telemetry sampled at `~10 Hz` captures **macroscopic trial-window device state** (sustained clocks, power envelope, thermal throttling regimes, and P-states). It must **never** be interpreted as the instantaneous hardware state of an individual sub-millisecond CUDA kernel.
