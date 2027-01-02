# Vision Inference Benchmark — Automated Experimental Report

## Provenance & Reproducibility Audit

- **Suite Manifest Present**: True | **Integrity Valid**: True | **Artifacts Verified**: 8/8

| Experiment | Run ID | Origin | Device | Seed | Git Commit | Dirty | Primary Artifact SHA-256 | Timestamp (UTC) |
|---|---|---|---|---:|---|---|---|---|
| exp_g_baseline_stability | `20270102T141235Z_gbaselines_3d8aec` | native | cuda | 42 | `fa73e345913c` | False | `640b9eca10aeb075...` | 2027-01-02T14:12:35.568260+00:00 |

### External Historical Reference Provenance

- **Historical Reference Status**: `not_provided`
- **Note**: No external --historical-results-dir was specified; Experiment G report and Figure 16 were generated standalone without historical Experiment F overlays.

## Hardware & Software Environment

- **OS**: Windows-11-10.0.26300-SP0
- **CPU**: Intel(R) Core(TM) i7-14700HX (20 physical / 28 logical cores)
- **Python / PyTorch / torchvision**: 3.12.3 / 2.14.1+cu126 / 0.29.1+cu126
- **CUDA Available**: True (CUDA 12.6, Driver 617.14)
- **GPU[0]**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, SM 8.9, BF16=True)
- **ONNX Runtime**: 1.23.2 (Providers: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
- **TensorRT**: Not installed

## Experiment G — GPU Telemetry & FP32 Baseline Stability

### Controlled Adaptive Precision Re-evaluation (250-Image Timing Subset)

| Model | Strict FP32 (ms) | Static BF16 AMP (ms) | Adaptive τ=0.02 (ms) | Static Speedup | Adaptive Speedup | Overhead vs Static (%) |
|---|---:|---:|---:|---:|---:|---:|
| `vit_b_16` | 1705.78 | 707.16 | 758.88 | 2.412× | 2.248× `[1.929, 2.464]` | +7.31% |
| `resnet50` | 597.25 | 257.74 | 303.96 | 2.317× | 1.965× `[1.761, 2.097]` | +17.93% |

#### Per-Session Adaptive Re-evaluation Breakdown

| Model | Session | PID | Strict FP32 (ms) | Static BF16 (ms) | Adaptive τ=0.02 (ms) | Adaptive Speedup | Flips (Static / Adapt) | Mean Temp (°C) | Mean Clock (MHz) | Clock Events | FP32 Stability |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `vit_b_16` | `reeval_vit_b_16_s0` | 24284 | 1636.12 | 649.04 | 670.34 | 2.441× | 0 / 0 | 77.0 | 2053 | `hw_slowdown, hw_thermal_slowdown, sw_power_cap, sw_thermal_slowdown` | `WARN` |
| `vit_b_16` | `reeval_vit_b_16_s1` | 61032 | 1741.68 | 682.24 | 708.18 | 2.459× | 0 / 0 | 78.3 | 1989 | `hw_slowdown, hw_thermal_slowdown, sw_power_cap, sw_thermal_slowdown` | `WARN` |
| `vit_b_16` | `reeval_vit_b_16_s2` | 59864 | 1739.54 | 790.21 | 898.12 | 1.937× | 0 / 0 | 78.3 | 1980 | `gpu_idle, hw_slowdown, hw_thermal_slowdown, sw_power_cap, sw_thermal_slowdown, unknown_0x400` | `WARN` |
| `resnet50` | `reeval_resnet50_s0` | 37000 | 599.44 | 251.62 | 284.72 | 2.105× | 1 / 0 | 78.0 | 2132 | `hw_slowdown, hw_thermal_slowdown, sw_power_cap, sw_thermal_slowdown, unknown_0x400` | `FAIL` |
| `resnet50` | `reeval_resnet50_s1` | 73256 | 596.40 | 251.78 | 287.88 | 2.072× | 1 / 0 | 78.2 | 2226 | `hw_slowdown, hw_thermal_slowdown, sw_power_cap, sw_thermal_slowdown, unknown_0x400` | `FAIL` |
| `resnet50` | `reeval_resnet50_s2` | 76788 | 595.92 | 269.82 | 339.28 | 1.756× | 1 / 0 | 77.6 | 2231 | `hw_slowdown, hw_thermal_slowdown, sw_power_cap, sw_thermal_slowdown, unknown_0x400` | `FAIL` |

## Generated Figures

- `fig20_adaptive_controlled_reeval.png` (vector sibling: `fig20_adaptive_controlled_reeval.svg`)
- `system_architecture.png` (vector sibling: `system_architecture.svg`)

