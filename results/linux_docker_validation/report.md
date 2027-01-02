# Vision Inference Benchmark — Automated Experimental Report

## Provenance & Reproducibility Audit

- **Suite Manifest Present**: True | **Integrity Valid**: True | **Artifacts Verified**: 6/6

| Experiment | Run ID | Origin | Device | Seed | Git Commit | Dirty | Primary Artifact SHA-256 | Timestamp (UTC) |
|---|---|---|---|---:|---|---|---|---|
| exp_h_linux_compile | `20261230T095227Z_hlinuxcomp_193c01` | native | cuda | 42 | `d4570f4e73d4` | False | `84d2df2920de5786...` | 2026-12-30T09:52:28.085454+00:00 |

## Hardware & Software Environment

- **OS**: Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.35
- **CPU**: Intel(R) Core(TM) i7-14700HX (14 physical / 28 logical cores)
- **Python / PyTorch / torchvision**: 3.11.11 / 2.6.0+cu124 / 0.21.0+cu124
- **CUDA Available**: True (CUDA 12.4, Driver 617.14)
- **GPU[0]**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, SM 8.9, BF16=True)
- **ONNX Runtime**: None (Providers: [])
- **TensorRT**: Not installed

## Experiment H — Linux Container & Native Triton `torch.compile` Validation

- **Runtime**: `Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.35` | **In Container**: True (`docker`) | **PyTorch**: `2.6.0+cu124` | **Triton**: `3.2.0`

| Model | B | N | Mode | Cold + 1st Pass (s) | Steady Mean (ms) | CV (%) | Throughput (img/s) | Speedup vs FP32 (95% CI) | Speedup vs BF16 Eager | Flips vs FP32 |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| `resnet50` | 1 | 64 | `eager_fp32` | 1.07 | 467.57 | 11.86 | 136.9 | 1.00× `[1.00, 1.00]` | 1.64× | 0 |
| `resnet50` | 1 | 64 | `eager_bf16_amp` | 1.49 | 764.72 | 10.12 | 83.7 | 0.61× `[0.54, 0.68]` | 1.00× | 0 |
| `resnet50` | 1 | 64 | `compile_default_bf16_amp` | 24.56 | 362.03 | 9.95 | 176.8 | 1.29× `[1.18, 1.41]` | 2.11× | 0 |
| `resnet50` | 1 | 64 | `compile_reduce_overhead_bf16_amp` | 12.35 | 92.45 | 0.29 | 692.3 | 5.06× `[4.68, 5.44]` | 8.27× | 0 |
| `resnet50` | 8 | 250 | `eager_fp32` | 0.64 | 510.82 | 2.49 | 489.4 | 1.00× `[1.00, 1.00]` | 0.67× | 0 |
| `resnet50` | 8 | 250 | `eager_bf16_amp` | 0.45 | 344.72 | 7.21 | 725.2 | 1.48× `[1.42, 1.53]` | 1.00× | 1 |
| `resnet50` | 8 | 250 | `compile_default_bf16_amp` | 35.46 | 218.76 | 14.07 | 1142.8 | 2.34× `[2.14, 2.53]` | 1.58× | 1 |
| `resnet50` | 8 | 250 | `compile_reduce_overhead_bf16_amp` | 18.07 | 181.30 | 1.26 | 1378.9 | 2.82× `[2.78, 2.86]` | 1.90× | 1 |
| `resnet50` | 32 | 250 | `eager_fp32` | 0.55 | 553.64 | 2.03 | 451.6 | 1.00× `[1.00, 1.00]` | 0.44× | 0 |
| `resnet50` | 32 | 250 | `eager_bf16_amp` | 0.27 | 242.39 | 2.13 | 1031.4 | 2.28× `[2.25, 2.31]` | 1.00× | 1 |
| `resnet50` | 32 | 250 | `compile_default_bf16_amp` | 22.71 | 181.47 | 4.08 | 1377.6 | 3.05× `[2.98, 3.12]` | 1.34× | 1 |
| `resnet50` | 32 | 250 | `compile_reduce_overhead_bf16_amp` | 9.01 | 178.68 | 2.80 | 1399.2 | 3.10× `[3.04, 3.16]` | 1.36× | 1 |
| `vit_b_16` | 1 | 64 | `eager_fp32` | 0.59 | 530.92 | 3.89 | 120.5 | 1.00× `[1.00, 1.00]` | 1.37× | 0 |
| `vit_b_16` | 1 | 64 | `eager_bf16_amp` | 0.89 | 727.28 | 5.75 | 88.0 | 0.73× `[0.70, 0.76]` | 1.00× | 0 |
| `vit_b_16` | 1 | 64 | `compile_default_bf16_amp` | 21.19 | 440.82 | 9.46 | 145.2 | 1.20× `[1.14, 1.27]` | 1.65× | 0 |
| `vit_b_16` | 1 | 64 | `compile_reduce_overhead_bf16_amp` | 15.93 | 270.61 | 2.06 | 236.5 | 1.96× `[1.93, 2.00]` | 2.69× | 0 |
| `vit_b_16` | 8 | 250 | `eager_fp32` | 1.73 | 1747.67 | 2.54 | 143.0 | 1.00× `[1.00, 1.00]` | 0.69× | 0 |
| `vit_b_16` | 8 | 250 | `eager_bf16_amp` | 1.17 | 1204.95 | 10.62 | 207.5 | 1.45× `[1.37, 1.52]` | 1.00× | 0 |
| `vit_b_16` | 8 | 250 | `compile_default_bf16_amp` | 53.33 | 1247.82 | 34.33 | 200.3 | 1.40× `[1.15, 1.62]` | 0.97× | 0 |
| `vit_b_16` | 8 | 250 | `compile_reduce_overhead_bf16_amp` | 32.43 | 1088.24 | 2.62 | 229.7 | 1.61× `[1.59, 1.62]` | 1.11× | 0 |
| `vit_b_16` | 32 | 250 | `eager_fp32` | 2.40 | 1701.86 | 2.43 | 146.9 | 1.00× `[1.00, 1.00]` | 0.40× | 0 |
| `vit_b_16` | 32 | 250 | `eager_bf16_amp` | 0.72 | 675.37 | 2.62 | 370.2 | 2.52× `[2.48, 2.56]` | 1.00× | 0 |
| `vit_b_16` | 32 | 250 | `compile_default_bf16_amp` | 35.08 | 599.88 | 6.95 | 416.8 | 2.84× `[2.74, 2.91]` | 1.13× | 0 |
| `vit_b_16` | 32 | 250 | `compile_reduce_overhead_bf16_amp` | 18.43 | 591.76 | 2.74 | 422.5 | 2.88× `[2.84, 2.91]` | 1.14× | 0 |

## Generated Figures

- `fig22_linux_docker_triton_compile.png` (vector sibling: `fig22_linux_docker_triton_compile.svg`)
- `system_architecture.png` (vector sibling: `system_architecture.svg`)

