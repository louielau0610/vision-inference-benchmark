# Vision Inference Benchmark — Automated Experimental Report

## Provenance & Reproducibility Audit

- **Suite Manifest Present**: True | **Integrity Valid**: True | **Artifacts Verified**: 8/8

| Experiment | Run ID | Origin | Device | Seed | Git Commit | Dirty | Primary Artifact SHA-256 | Timestamp (UTC) |
|---|---|---|---|---:|---|---|---|---|
| exp_g6_isolated_residency | `20261230T055613Z_g6isolated_ec31c3` | native | cuda | 42 | `b8e009aec12a` | False | `538f11012a5a2328...` | 2026-12-30T05:56:13.406985+00:00 |

## Hardware & Software Environment

- **OS**: Windows-11-10.0.26300-SP0
- **CPU**: Intel(R) Core(TM) i7-14700HX (20 physical / 28 logical cores)
- **Python / PyTorch / torchvision**: 3.12.3 / 2.14.1+cu126 / 0.29.1+cu126
- **CUDA Available**: True (CUDA 12.6, Driver 617.14)
- **GPU[0]**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, SM 8.9, BF16=True)
- **ONNX Runtime**: 1.23.2 (Providers: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
- **TensorRT**: Not installed

## Experiment G6 — Isolated-Process Memory Residency Ablation

- **Model**: `vit_b_16` B=32 | **Timing Subset Fingerprint**: `b5c2a9a9694fba17` | **Independent Balanced Blocks**: 3 | **Trials/Process**: 5 | **Unique OS PIDs**: 12
- **Primary Independent Unit**: Isolated OS subprocess (one process per `(block, condition)`). Within-process trials are reported separately and are not treated as independent processes.

| Condition | Processes | Process Mean (ms) | Between-Proc SD (ms) | Within-Proc SD (ms) | Post-Residency Alloc (MiB) | Peak Alloc (MiB) | Peak Reserved (MiB) | NVML Used Max (MiB) | Max Logit Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_standalone_fp32` | 3 | 1967.80 | 35.23 | 51.40 | 473.8 | 722.4 | 844.0 | 2138.1 | 0.00e+00 |
| `R1_fp32_plus_fp16_model_copy` | 3 | 2002.88 | 289.41 | 174.60 | 650.1 | 898.7 | 1004.0 | 2297.7 | 0.00e+00 |
| `R2_fp32_plus_inert_tensor` | 3 | 1910.86 | 156.83 | 55.64 | 639.8 | 888.4 | 1010.0 | 2303.6 | 0.00e+00 |
| `R3_cast_fp16_engine_context` | 3 | 2019.68 | 242.46 | 106.07 | 650.1 | 898.7 | 1004.0 | 2304.6 | 0.00e+00 |

## Generated Figures

- `fig21_isolated_residency_ablation.png` (vector sibling: `fig21_isolated_residency_ablation.svg`)
- `system_architecture.png` (vector sibling: `system_architecture.svg`)

