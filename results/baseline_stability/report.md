# Vision Inference Benchmark — Automated Experimental Report

## Provenance & Reproducibility Audit

- **Suite Manifest Present**: True | **Integrity Valid**: True | **Artifacts Verified**: 9/9

| Experiment | Run ID | Origin | Device | Seed | Git Commit | Dirty | Timestamp (UTC) |
|---|---|---|---|---:|---|---|---|
| exp_g_baseline_stability | `20261230T034736Z_gbaselines_2415a4` | native | cuda | 42 | `8b5c52caca73` | False | 2026-12-30T03:47:36.310278+00:00 |

## Hardware & Software Environment

- **OS**: Windows-11-10.0.26300-SP0
- **CPU**: Intel(R) Core(TM) i7-14700HX (20 physical / 28 logical cores)
- **Python / PyTorch / torchvision**: 3.12.3 / 2.14.1+cu126 / 0.29.1+cu126
- **CUDA Available**: True (CUDA 12.6, Driver 617.14)
- **GPU[0]**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, SM 8.9, BF16=True)
- **ONNX Runtime**: 1.23.2 (Providers: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
- **TensorRT**: Not installed

## Experiment G — GPU Telemetry & FP32 Baseline Stability

- **Primary Workload**: `vit_b_16` B=32 | **Sessions**: 3 | **Total Trials**: 210 | **Overall Stability Verdict**: `PASS`
- **Telemetry Overhead (`nvml`, 100.0 ms)**: `+0.883%` (95% CI `[-1.5514813038861612, 3.463570237173838]%`, effective `10.8` Hz)

| Condition | N | Mean (ms) | Median (ms) | Std (ms) | CV (%) | 95% CI (ms) | Δ vs G0 (%) |
|---|---:|---:|---:|---:|---:|---|---:|
| `G0_standalone_fp32` | 30 | 1589.54 | 1570.68 | 46.25 | 2.91 | [1573.6, 1607.0] | 0.00% (ref) |
| `G1_amp_bf16_context` | 30 | 1594.95 | 1571.31 | 49.36 | 3.09 | [1578.8, 1613.0] | +0.34% |
| `G1_amp_fp16_context` | 30 | 1604.28 | 1613.67 | 40.05 | 2.50 | [1590.0, 1618.3] | +0.93% |
| `G2_cast_bf16_context` | 30 | 1590.55 | 1566.35 | 44.64 | 2.81 | [1575.0, 1607.1] | +0.06% |
| `G2_cast_fp16_context` | 30 | 1599.35 | 1568.20 | 57.78 | 3.61 | [1580.3, 1619.6] | +0.62% |
| `G3_residency_cast_copy` | 30 | 1607.28 | 1619.30 | 49.24 | 3.06 | [1589.9, 1625.1] | +1.12% |
| `G3_residency_inert_tensor` | 30 | 1585.86 | 1568.69 | 35.38 | 2.23 | [1573.1, 1598.6] | -0.23% |

### Controlled Adaptive Precision Re-evaluation (250-Image Timing Subset)

| Model | Strict FP32 (ms) | Static BF16 AMP (ms) | Adaptive τ=0.02 (ms) | Static Speedup | Adaptive Speedup | Overhead vs Static (%) |
|---|---:|---:|---:|---:|---:|---:|
| `vit_b_16` | 1612.08 | 638.68 | 654.01 | 2.52× | 2.46× | +2.40% |
| `resnet50` | 559.97 | 235.32 | 263.19 | 2.38× | 2.13× | +11.84% |

## Generated Figures

- `fig16_fp32_baseline_contexts.png` (vector sibling: `fig16_fp32_baseline_contexts.svg`)
- `fig17_gpu_telemetry_timeline.png` (vector sibling: `fig17_gpu_telemetry_timeline.svg`)
- `fig18_order_and_cross_session.png` (vector sibling: `fig18_order_and_cross_session.svg`)
- `fig19_timing_methodology_comparison.png` (vector sibling: `fig19_timing_methodology_comparison.svg`)
- `fig20_adaptive_controlled_reeval.png` (vector sibling: `fig20_adaptive_controlled_reeval.svg`)
- `system_architecture.png` (vector sibling: `system_architecture.svg`)

