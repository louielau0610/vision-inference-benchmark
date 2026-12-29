# Vision Inference Benchmark — Automated Experimental Report

## Hardware & Software Environment

- **OS**: Windows-11-10.0.26300-SP0
- **CPU**: Intel(R) Core(TM) i7-14700HX (20 physical / 28 logical cores)
- **Python / PyTorch / torchvision**: 3.12.3 / 2.14.1+cu126 / 0.29.1+cu126
- **CUDA Available**: True (CUDA 12.6, Driver 617.14)
- **GPU[0]**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, SM 8.9, BF16=True)
- **ONNX Runtime**: 1.23.2 (Providers: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
- **TensorRT**: Not installed

## Experiment A — Batch Size Scaling

| Model | Precision | Batch | Mean Latency (ms) | P95 (ms) | Amortized (ms/img) | Throughput (img/s) | Speedup vs B=1 | Peak Mem (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| resnet50 | fp32 | 1 | 18.85 ± 4.67 | 37.49 | 18.85 | 55.6 | 1.00× | 133.8 | ok |
| resnet50 | fp32 | 2 | 32.06 ± 19.93 | 46.25 | 16.03 | 84.9 | 1.53× | 135.7 | ok |
| resnet50 | fp32 | 4 | 22.36 ± 12.54 | 41.85 | 5.59 | 221.2 | 3.98× | 148.2 | ok |
| resnet50 | fp32 | 8 | 45.10 ± 35.11 | 185.90 | 5.64 | 288.1 | 5.18× | 190.1 | ok |
| resnet50 | fp32 | 16 | 55.59 ± 24.26 | 158.43 | 3.47 | 331.9 | 5.97× | 277.4 | ok |
| resnet50 | fp32 | 32 | 104.72 ± 48.68 | 288.92 | 3.27 | 342.5 | 6.16× | 442.8 | ok |
| resnet50 | fp32 | 64 | 160.92 ± 6.65 | 177.51 | 2.51 | 398.3 | 7.17× | 779.7 | ok |
| resnet50 | fp32 | 128 | 328.20 ± 14.03 | 365.18 | 2.56 | 390.6 | 7.03× | 1453.9 | ok |
| resnet50 | fp16_amp | 1 | 30.92 ± 19.98 | 69.55 | 30.92 | 40.2 | 1.00× | 117.0 | ok |
| resnet50 | fp16_amp | 2 | 23.19 ± 7.12 | 37.00 | 11.59 | 93.6 | 2.33× | 118.0 | ok |
| resnet50 | fp16_amp | 4 | 27.47 ± 5.75 | 50.36 | 6.87 | 150.7 | 3.75× | 130.1 | ok |
| resnet50 | fp16_amp | 8 | 30.45 ± 14.22 | 90.68 | 3.81 | 313.1 | 7.79× | 153.6 | ok |
| resnet50 | fp16_amp | 16 | 42.37 ± 49.16 | 142.69 | 2.65 | 673.8 | 16.77× | 201.1 | ok |
| resnet50 | fp16_amp | 32 | 52.77 ± 35.44 | 136.20 | 1.65 | 775.6 | 19.30× | 285.5 | ok |
| resnet50 | fp16_amp | 64 | 74.04 ± 9.49 | 92.80 | 1.16 | 875.9 | 21.79× | 461.2 | ok |
| resnet50 | fp16_amp | 128 | 145.24 ± 11.98 | 171.99 | 1.13 | 885.9 | 22.04× | 816.9 | ok |
| resnet50 | bf16_amp | 1 | 20.78 ± 8.48 | 42.22 | 20.78 | 53.6 | 1.00× | 117.0 | ok |
| resnet50 | bf16_amp | 2 | 20.73 ± 8.25 | 42.98 | 10.36 | 107.8 | 2.01× | 118.0 | ok |
| resnet50 | bf16_amp | 4 | 21.56 ± 7.87 | 41.21 | 5.39 | 204.1 | 3.81× | 130.1 | ok |
| resnet50 | bf16_amp | 8 | 18.59 ± 5.48 | 35.96 | 2.32 | 455.0 | 8.49× | 153.6 | ok |
| resnet50 | bf16_amp | 16 | 22.35 ± 3.70 | 36.35 | 1.40 | 732.7 | 13.67× | 201.1 | ok |
| resnet50 | bf16_amp | 32 | 33.15 ± 4.18 | 44.85 | 1.04 | 976.0 | 18.21× | 286.5 | ok |
| resnet50 | bf16_amp | 64 | 73.34 ± 9.93 | 94.35 | 1.15 | 883.9 | 16.49× | 461.2 | ok |
| resnet50 | bf16_amp | 128 | 146.82 ± 20.45 | 184.27 | 1.15 | 883.5 | 16.48× | 816.9 | ok |
| vit_b_16 | fp32 | 1 | 13.13 ± 1.78 | 19.75 | 13.13 | 77.3 | 1.00× | 347.1 | ok |
| vit_b_16 | fp32 | 2 | 18.33 ± 2.28 | 24.43 | 9.16 | 110.5 | 1.43× | 360.2 | ok |
| vit_b_16 | fp32 | 4 | 34.10 ± 1.99 | 42.35 | 8.52 | 117.6 | 1.52× | 371.3 | ok |
| vit_b_16 | fp32 | 8 | 73.63 ± 20.52 | 78.87 | 9.20 | 113.9 | 1.47× | 403.8 | ok |
| vit_b_16 | fp32 | 16 | 135.00 ± 3.85 | 161.79 | 8.44 | 118.6 | 1.53× | 468.2 | ok |
| vit_b_16 | fp32 | 32 | 267.29 ± 15.52 | 325.89 | 8.35 | 120.0 | 1.55× | 597.7 | ok |
| vit_b_16 | fp32 | 64 | 528.68 ± 20.22 | 616.34 | 8.26 | 121.2 | 1.57× | 856.4 | ok |
| vit_b_16 | fp32 | 128 | 1108.62 ± 49.36 | 1287.31 | 8.66 | 115.6 | 1.50× | 1375.0 | ok |
| vit_b_16 | fp16_amp | 1 | 16.61 ± 3.31 | 27.90 | 16.61 | 61.8 | 1.00× | 349.2 | ok |
| vit_b_16 | fp16_amp | 2 | 19.52 ± 1.78 | 26.89 | 9.76 | 103.1 | 1.67× | 358.4 | ok |
| vit_b_16 | fp16_amp | 4 | 24.28 ± 0.42 | 29.58 | 6.07 | 164.8 | 2.67× | 363.1 | ok |
| vit_b_16 | fp16_amp | 8 | 31.91 ± 1.42 | 36.47 | 3.99 | 251.1 | 4.06× | 385.1 | ok |
| vit_b_16 | fp16_amp | 16 | 50.79 ± 2.69 | 58.89 | 3.17 | 315.8 | 5.11× | 431.3 | ok |
| vit_b_16 | fp16_amp | 32 | 100.21 ± 5.79 | 114.06 | 3.13 | 320.1 | 5.18× | 523.6 | ok |
| vit_b_16 | fp16_amp | 64 | 186.95 ± 5.98 | 217.54 | 2.92 | 342.6 | 5.55× | 708.4 | ok |
| vit_b_16 | fp16_amp | 128 | 372.85 ± 17.60 | 421.52 | 2.91 | 343.9 | 5.57× | 1078.7 | ok |
| vit_b_16 | bf16_amp | 1 | 16.34 ± 2.53 | 24.16 | 16.34 | 62.4 | 1.00× | 349.2 | ok |
| vit_b_16 | bf16_amp | 2 | 28.60 ± 2.34 | 33.53 | 14.30 | 70.3 | 1.13× | 358.4 | ok |
| vit_b_16 | bf16_amp | 4 | 32.78 ± 1.28 | 37.80 | 8.20 | 122.2 | 1.96× | 363.1 | ok |
| vit_b_16 | bf16_amp | 8 | 42.14 ± 1.53 | 48.76 | 5.27 | 190.0 | 3.04× | 385.1 | ok |
| vit_b_16 | bf16_amp | 16 | 60.33 ± 2.19 | 68.67 | 3.77 | 265.5 | 4.25× | 431.3 | ok |
| vit_b_16 | bf16_amp | 32 | 98.45 ± 4.83 | 108.62 | 3.08 | 325.7 | 5.22× | 523.6 | ok |
| vit_b_16 | bf16_amp | 64 | 182.67 ± 10.46 | 207.51 | 2.85 | 351.3 | 5.63× | 708.4 | ok |
| vit_b_16 | bf16_amp | 128 | 373.69 ± 23.84 | 424.82 | 2.92 | 343.6 | 5.50× | 1078.7 | ok |
| mobilenet_v3_large | fp32 | 1 | 14.82 ± 2.66 | 23.47 | 14.82 | 69.2 | 1.00× | 37.8 | ok |
| mobilenet_v3_large | fp32 | 2 | 15.43 ± 1.80 | 23.81 | 7.72 | 131.2 | 1.90× | 44.2 | ok |
| mobilenet_v3_large | fp32 | 4 | 15.10 ± 0.48 | 22.70 | 3.78 | 265.1 | 3.83× | 59.1 | ok |
| mobilenet_v3_large | fp32 | 8 | 14.97 ± 0.80 | 21.89 | 1.87 | 535.5 | 7.74× | 89.0 | ok |
| mobilenet_v3_large | fp32 | 16 | 15.03 ± 2.01 | 22.53 | 0.94 | 1080.4 | 15.61× | 150.7 | ok |
| mobilenet_v3_large | fp32 | 32 | 17.29 ± 0.55 | 21.19 | 0.54 | 1852.8 | 26.78× | 268.1 | ok |
| mobilenet_v3_large | fp32 | 64 | 41.45 ± 1.64 | 48.84 | 0.65 | 1546.1 | 22.35× | 508.0 | ok |
| mobilenet_v3_large | fp32 | 128 | 87.30 ± 3.09 | 100.15 | 0.68 | 1467.7 | 21.21× | 985.3 | ok |
| mobilenet_v3_large | fp16_amp | 1 | 18.46 ± 1.52 | 27.60 | 18.46 | 54.5 | 1.00× | 34.0 | ok |
| mobilenet_v3_large | fp16_amp | 2 | 19.66 ± 1.11 | 27.87 | 9.83 | 102.0 | 1.87× | 37.3 | ok |
| mobilenet_v3_large | fp16_amp | 4 | 17.65 ± 2.58 | 27.38 | 4.41 | 230.2 | 4.23× | 46.2 | ok |
| mobilenet_v3_large | fp16_amp | 8 | 18.38 ± 2.39 | 28.39 | 2.30 | 441.1 | 8.10× | 61.5 | ok |
| mobilenet_v3_large | fp16_amp | 16 | 19.67 ± 2.06 | 27.55 | 1.23 | 819.9 | 15.05× | 93.6 | ok |
| mobilenet_v3_large | fp16_amp | 32 | 18.07 ± 1.55 | 26.96 | 0.56 | 1781.6 | 32.71× | 159.9 | ok |
| mobilenet_v3_large | fp16_amp | 64 | 18.40 ± 1.42 | 24.50 | 0.29 | 3495.0 | 64.16× | 286.5 | ok |
| mobilenet_v3_large | fp16_amp | 128 | 41.19 ± 1.40 | 46.08 | 0.32 | 3110.3 | 57.10× | 545.3 | ok |
| mobilenet_v3_large | bf16_amp | 1 | 20.21 ± 0.82 | 29.73 | 20.21 | 49.6 | 1.00× | 34.0 | ok |
| mobilenet_v3_large | bf16_amp | 2 | 21.42 ± 2.85 | 30.48 | 10.71 | 94.8 | 1.91× | 37.3 | ok |
| mobilenet_v3_large | bf16_amp | 4 | 21.71 ± 1.22 | 31.25 | 5.43 | 184.7 | 3.73× | 46.2 | ok |
| mobilenet_v3_large | bf16_amp | 8 | 19.42 ± 0.76 | 28.31 | 2.43 | 412.4 | 8.32× | 61.5 | ok |
| mobilenet_v3_large | bf16_amp | 16 | 20.69 ± 3.22 | 30.77 | 1.29 | 787.5 | 15.89× | 93.6 | ok |
| mobilenet_v3_large | bf16_amp | 32 | 20.81 ± 1.74 | 30.65 | 0.65 | 1546.3 | 31.20× | 159.9 | ok |
| mobilenet_v3_large | bf16_amp | 64 | 22.66 ± 1.89 | 27.18 | 0.35 | 2840.3 | 57.31× | 286.5 | ok |
| mobilenet_v3_large | bf16_amp | 128 | 47.69 ± 4.15 | 57.54 | 0.37 | 2699.8 | 54.48× | 545.3 | ok |

## Experiment B — Precision vs. Reliability

| Model | Precision | TF32 | Top-1 Acc (%) | Top-5 Acc (%) | Top-1 Agreement (%) | Flips | Logit MAE | Max Abs Err | Cosine Sim | KL Div |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| resnet50 | fp32 | False | 87.18 | 98.90 | 100.00 | 0/3925 | 0.00000 | 0.0000 | 1.000000 | 0.000000 |
| resnet50 | fp32_tf32 | True | 87.16 | 98.90 | 99.92 | 3/3925 | 0.00086 | 0.0704 | 0.999996 | 0.000002 |
| resnet50 | fp16_amp | False | 87.16 | 98.90 | 99.92 | 3/3925 | 0.00114 | 0.1793 | 0.999992 | 0.000004 |
| resnet50 | bf16_amp | False | 87.18 | 98.90 | 99.64 | 14/3925 | 0.00805 | 0.6637 | 0.999606 | 0.000229 |
| resnet50 | fp16_cast | False | 87.21 | 98.90 | 99.92 | 3/3925 | 0.00138 | 0.2135 | 0.999990 | 0.000006 |
| resnet50 | bf16_cast | False | 87.18 | 98.90 | 99.59 | 16/3925 | 0.01006 | 0.8708 | 0.999427 | 0.000365 |
| vit_b_16 | fp32 | False | 91.41 | 99.44 | 100.00 | 0/3925 | 0.00000 | 0.0000 | 1.000000 | 0.000000 |
| vit_b_16 | fp32_tf32 | True | 91.41 | 99.44 | 100.00 | 0/3925 | 0.00068 | 0.1228 | 0.999997 | 0.000000 |
| vit_b_16 | fp16_amp | False | 91.44 | 99.44 | 99.97 | 1/3925 | 0.00076 | 0.1283 | 0.999997 | 0.000001 |
| vit_b_16 | bf16_amp | False | 91.52 | 99.44 | 99.90 | 4/3925 | 0.00567 | 0.6507 | 0.999843 | 0.000057 |
| vit_b_16 | fp16_cast | False | 91.41 | 99.44 | 100.00 | 0/3925 | 0.00087 | 0.1190 | 0.999997 | 0.000001 |
| vit_b_16 | bf16_cast | False | 91.52 | 99.44 | 99.85 | 6/3925 | 0.00660 | 0.6576 | 0.999816 | 0.000066 |
| mobilenet_v3_large | fp32 | False | 80.41 | 96.99 | 100.00 | 0/3925 | 0.00000 | 0.0000 | 1.000000 | 0.000000 |
| mobilenet_v3_large | fp32_tf32 | True | 80.36 | 96.99 | 99.95 | 2/3925 | 0.00155 | 0.0388 | 0.999997 | 0.000004 |
| mobilenet_v3_large | fp16_amp | False | 80.38 | 96.99 | 99.87 | 5/3925 | 0.00317 | 0.1476 | 0.999986 | 0.000015 |
| mobilenet_v3_large | bf16_amp | False | 80.46 | 96.92 | 98.75 | 49/3925 | 0.02671 | 1.6150 | 0.998948 | 0.001013 |
| mobilenet_v3_large | fp16_cast | False | 80.33 | 96.97 | 99.90 | 4/3925 | 0.00485 | 0.1389 | 0.999968 | 0.000034 |
| mobilenet_v3_large | bf16_cast | False | 80.56 | 96.79 | 98.50 | 59/3925 | 0.03917 | 3.1964 | 0.997730 | 0.002134 |

## Experiment C — Region-Level Batched Inference

| Model | Regions/Img | Strategy | Batches | Total (ms) | Preproc (ms) | Forward (ms) | Regions/s | Speedup | Peak Mem (MiB) | Missing | Order Exact | Top-1 Agree |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| resnet50 | 1 | sequential | 8 | 169.67 | 28.56 | 137.50 | 47.5 | 1.00× | 133.8 | 0 | True | 100.00% |
| resnet50 | 1 | per_image | 8 | 200.20 | 47.59 | 149.24 | 41.9 | 0.88× | 133.8 | 0 | True | 100.00% |
| resnet50 | 1 | cross_image | 1 | 70.01 | 26.94 | 41.49 | 114.8 | 2.41× | 190.1 | 0 | True | 100.00% |
| resnet50 | 1 | dynamic_microbatch | 1 | 66.48 | 26.04 | 38.77 | 120.5 | 2.53× | 190.1 | 0 | True | 100.00% |
| resnet50 | 4 | sequential | 32 | 691.22 | 115.30 | 562.43 | 46.3 | 1.00× | 133.8 | 0 | True | 100.00% |
| resnet50 | 4 | per_image | 8 | 252.34 | 84.37 | 161.93 | 127.0 | 2.74× | 148.2 | 0 | True | 100.00% |
| resnet50 | 4 | cross_image | 1 | 251.65 | 116.55 | 129.58 | 130.8 | 2.82× | 442.8 | 0 | True | 100.00% |
| resnet50 | 4 | dynamic_microbatch | 1 | 250.50 | 113.87 | 129.39 | 129.7 | 2.80× | 442.8 | 0 | True | 100.00% |
| resnet50 | 8 | sequential | 64 | 1365.02 | 204.64 | 1134.48 | 47.1 | 1.00× | 133.8 | 0 | True | 100.00% |
| resnet50 | 8 | per_image | 8 | 450.12 | 179.07 | 262.08 | 143.4 | 3.05× | 190.1 | 0 | True | 100.00% |
| resnet50 | 8 | cross_image | 2 | 495.18 | 233.21 | 249.34 | 131.6 | 2.80× | 442.8 | 0 | True | 100.00% |
| resnet50 | 8 | dynamic_microbatch | 2 | 468.01 | 205.19 | 249.23 | 136.9 | 2.91× | 442.8 | 0 | True | 100.00% |
| resnet50 | 16 | sequential | 128 | 2643.11 | 400.97 | 2194.72 | 48.5 | 1.00× | 133.8 | 0 | True | 100.00% |
| resnet50 | 16 | per_image | 8 | 861.31 | 361.13 | 485.68 | 149.3 | 3.08× | 277.4 | 0 | True | 100.00% |
| resnet50 | 16 | cross_image | 4 | 929.32 | 416.40 | 484.94 | 137.8 | 2.84× | 442.8 | 0 | True | 100.00% |
| resnet50 | 16 | dynamic_microbatch | 4 | 955.44 | 443.10 | 485.40 | 134.3 | 2.77× | 442.8 | 0 | True | 100.00% |
| resnet50 | 32 | sequential | 256 | 5435.12 | 852.51 | 4493.90 | 47.1 | 1.00× | 133.8 | 0 | True | 100.00% |
| resnet50 | 32 | per_image | 8 | 1912.19 | 896.40 | 965.34 | 134.1 | 2.84× | 442.8 | 0 | True | 100.00% |
| resnet50 | 32 | cross_image | 8 | 1988.70 | 936.59 | 1000.27 | 129.3 | 2.74× | 442.8 | 0 | True | 100.00% |
| resnet50 | 32 | dynamic_microbatch | 8 | 1940.00 | 924.91 | 961.75 | 132.0 | 2.80× | 442.8 | 0 | True | 100.00% |
| resnet50 | 64 | sequential | 512 | 11254.72 | 1753.95 | 9322.50 | 45.5 | 1.00× | 133.8 | 0 | True | 100.00% |
| resnet50 | 64 | per_image | 16 | 3724.73 | 1726.70 | 1913.44 | 137.7 | 3.03× | 442.8 | 0 | True | 100.00% |
| resnet50 | 64 | cross_image | 16 | 3690.21 | 1645.49 | 1949.97 | 138.8 | 3.05× | 442.8 | 0 | True | 100.00% |
| resnet50 | 64 | dynamic_microbatch | 16 | 3803.05 | 1803.77 | 1913.96 | 134.9 | 2.96× | 442.8 | 0 | True | 100.00% |
| vit_b_16 | 1 | sequential | 8 | 178.98 | 27.87 | 147.58 | 44.9 | 1.00× | 349.0 | 0 | True | 100.00% |
| vit_b_16 | 1 | per_image | 8 | 179.89 | 30.17 | 146.30 | 44.7 | 1.00× | 349.0 | 0 | True | 100.00% |
| vit_b_16 | 1 | cross_image | 1 | 110.19 | 23.04 | 85.50 | 72.6 | 1.62× | 405.5 | 0 | True | 100.00% |
| vit_b_16 | 1 | dynamic_microbatch | 1 | 108.77 | 21.87 | 85.40 | 73.5 | 1.64× | 405.5 | 0 | True | 100.00% |
| vit_b_16 | 4 | sequential | 32 | 674.87 | 111.77 | 550.02 | 47.6 | 1.00× | 349.0 | 0 | True | 100.00% |
| vit_b_16 | 4 | per_image | 8 | 462.67 | 93.65 | 362.82 | 69.3 | 1.46× | 373.2 | 0 | True | 100.00% |
| vit_b_16 | 4 | cross_image | 1 | 443.08 | 103.33 | 333.53 | 72.2 | 1.52× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 4 | dynamic_microbatch | 1 | 438.86 | 98.71 | 333.53 | 72.9 | 1.53× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 8 | sequential | 64 | 1360.92 | 216.29 | 1116.97 | 47.1 | 1.00× | 349.0 | 0 | True | 100.00% |
| vit_b_16 | 8 | per_image | 8 | 875.65 | 173.75 | 691.74 | 73.3 | 1.56× | 405.5 | 0 | True | 100.00% |
| vit_b_16 | 8 | cross_image | 2 | 869.87 | 199.11 | 663.18 | 73.6 | 1.56× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 8 | dynamic_microbatch | 2 | 867.16 | 196.49 | 663.32 | 73.8 | 1.57× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 16 | sequential | 128 | 2726.03 | 440.56 | 2236.93 | 47.0 | 1.00× | 349.0 | 0 | True | 100.00% |
| vit_b_16 | 16 | per_image | 8 | 1635.81 | 290.64 | 1329.86 | 78.3 | 1.67× | 470.2 | 0 | True | 100.00% |
| vit_b_16 | 16 | cross_image | 4 | 1743.22 | 401.15 | 1323.53 | 73.5 | 1.57× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 16 | dynamic_microbatch | 4 | 1779.87 | 435.77 | 1323.50 | 72.0 | 1.53× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 32 | sequential | 256 | 5429.37 | 851.50 | 4485.59 | 47.2 | 1.00× | 349.0 | 0 | True | 100.00% |
| vit_b_16 | 32 | per_image | 8 | 3477.85 | 802.00 | 2643.14 | 73.7 | 1.56× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 32 | cross_image | 8 | 3463.98 | 790.47 | 2643.63 | 73.9 | 1.57× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 32 | dynamic_microbatch | 8 | 3495.22 | 824.75 | 2643.08 | 73.3 | 1.55× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 64 | sequential | 512 | 10908.92 | 1747.40 | 8977.28 | 46.9 | 1.00× | 349.0 | 0 | True | 100.00% |
| vit_b_16 | 64 | per_image | 16 | 6864.02 | 1568.77 | 5238.47 | 74.6 | 1.59× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 64 | cross_image | 16 | 6886.41 | 1592.65 | 5232.92 | 74.4 | 1.58× | 599.6 | 0 | True | 100.00% |
| vit_b_16 | 64 | dynamic_microbatch | 16 | 6940.24 | 1641.92 | 5233.78 | 73.8 | 1.57× | 599.6 | 0 | True | 100.00% |

## Experiment D — Backend Comparison

| Model | Precision | Backend | Batch | Export/Compile (ms) | Cold Start (ms) | Steady Lat (ms) | Throughput (img/s) | Speedup | Logit MAE | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| resnet50 | fp32 | pytorch_eager | 1 | 0.0 | 23.66 | 11.80 | 84.8 | 1.00× | 0.00000 | ok |
| resnet50 | fp32 | pytorch_eager | 8 | 0.0 | 23.66 | 30.84 | 259.4 | 1.00× | 0.00000 | ok |
| resnet50 | fp32 | pytorch_eager | 32 | 0.0 | 23.66 | 118.25 | 270.6 | 1.00× | 0.00000 | ok |
| resnet50 | fp32 | onnxruntime | 1 | 2750.6 | 334.68 | 6.40 | 156.7 | 1.85× | 0.00043 | ok |
| resnet50 | fp32 | onnxruntime | 8 | 2750.6 | 334.68 | 24.75 | 323.3 | 1.25× | 0.00085 | ok |
| resnet50 | fp32 | onnxruntime | 32 | 2750.6 | 334.68 | 99.37 | 322.0 | 1.19× | 0.00076 | ok |
| resnet50 | fp32 | torch_compile | 1 | 88272.8 | 88255.53 | 10.24 | 97.7 | 1.15× | 0.00000 | ok |
| resnet50 | fp32 | torch_compile | 8 | 88272.8 | 88255.53 | 27.20 | 294.1 | 1.13× | 0.00000 | ok |
| resnet50 | fp32 | torch_compile | 32 | 88272.8 | 88255.53 | 95.55 | 334.9 | 1.24× | 0.00000 | ok |
| resnet50 | fp32 | tensorrt | 1 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| resnet50 | fp32 | tensorrt | 8 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| resnet50 | fp32 | tensorrt | 32 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| resnet50 | fp16_cast | pytorch_eager | 1 | 0.0 | 567.92 | 18.61 | 53.8 | 1.00× | 0.00167 | ok |
| resnet50 | fp16_cast | pytorch_eager | 8 | 0.0 | 567.92 | 15.91 | 503.0 | 1.00× | 0.00108 | ok |
| resnet50 | fp16_cast | pytorch_eager | 32 | 0.0 | 567.92 | 52.67 | 607.5 | 1.00× | 0.00120 | ok |
| resnet50 | fp16_cast | onnxruntime | 1 | 3236.5 | 354.31 | 6.93 | 147.8 | 2.75× | 0.00346 | ok |
| resnet50 | fp16_cast | onnxruntime | 8 | 3236.5 | 354.31 | 14.73 | 543.0 | 1.08× | 0.00243 | ok |
| resnet50 | fp16_cast | onnxruntime | 32 | 3236.5 | 354.31 | 55.23 | 579.4 | 0.95× | 0.00259 | ok |
| resnet50 | fp16_cast | torch_compile | 1 | 38144.5 | 38141.17 | 6.36 | 157.5 | 2.93× | 0.00158 | ok |
| resnet50 | fp16_cast | torch_compile | 8 | 38144.5 | 38141.17 | 10.53 | 759.7 | 1.51× | 0.00110 | ok |
| resnet50 | fp16_cast | torch_compile | 32 | 38144.5 | 38141.17 | 39.95 | 801.0 | 1.32× | 0.00120 | ok |
| resnet50 | fp16_cast | tensorrt | 1 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| resnet50 | fp16_cast | tensorrt | 8 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| resnet50 | fp16_cast | tensorrt | 32 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| vit_b_16 | fp32 | pytorch_eager | 1 | 0.0 | 17.38 | 15.38 | 65.0 | 1.00× | 0.00000 | ok |
| vit_b_16 | fp32 | pytorch_eager | 8 | 0.0 | 17.38 | 84.57 | 94.6 | 1.00× | 0.00000 | ok |
| vit_b_16 | fp32 | pytorch_eager | 32 | 0.0 | 17.38 | 329.05 | 97.2 | 1.00× | 0.00000 | ok |
| vit_b_16 | fp32 | onnxruntime | 1 | — | — | — | — | — | — | ONNX export failed for model=vit_b_16 precision=fp32: Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported |
| vit_b_16 | fp32 | onnxruntime | 8 | — | — | — | — | — | — | ONNX export failed for model=vit_b_16 precision=fp32: Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported |
| vit_b_16 | fp32 | onnxruntime | 32 | — | — | — | — | — | — | ONNX export failed for model=vit_b_16 precision=fp32: Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported |
| vit_b_16 | fp32 | torch_compile | 1 | 25590.4 | 25586.99 | 15.49 | 64.5 | 0.99× | 0.00000 | ok |
| vit_b_16 | fp32 | torch_compile | 8 | 25590.4 | 25586.99 | 203.65 | 39.3 | 0.42× | 0.00000 | ok |
| vit_b_16 | fp32 | torch_compile | 32 | 25590.4 | 25586.99 | 526.91 | 60.7 | 0.62× | 0.00000 | ok |
| vit_b_16 | fp32 | tensorrt | 1 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| vit_b_16 | fp32 | tensorrt | 8 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| vit_b_16 | fp32 | tensorrt | 32 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| vit_b_16 | fp16_cast | pytorch_eager | 1 | 0.0 | 24.58 | 12.20 | 82.1 | 1.00× | 0.00048 | ok |
| vit_b_16 | fp16_cast | pytorch_eager | 8 | 0.0 | 24.58 | 28.09 | 284.8 | 1.00× | 0.00046 | ok |
| vit_b_16 | fp16_cast | pytorch_eager | 32 | 0.0 | 24.58 | 105.36 | 303.7 | 1.00× | 0.00045 | ok |
| vit_b_16 | fp16_cast | onnxruntime | 1 | — | — | — | — | — | — | ONNX export failed for model=vit_b_16 precision=fp16_cast: Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported |
| vit_b_16 | fp16_cast | onnxruntime | 8 | — | — | — | — | — | — | ONNX export failed for model=vit_b_16 precision=fp16_cast: Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported |
| vit_b_16 | fp16_cast | onnxruntime | 32 | — | — | — | — | — | — | ONNX export failed for model=vit_b_16 precision=fp16_cast: Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported |
| vit_b_16 | fp16_cast | torch_compile | 1 | 22497.9 | 22494.72 | 7.16 | 140.1 | 1.71× | 0.00035 | ok |
| vit_b_16 | fp16_cast | torch_compile | 8 | 22497.9 | 22494.72 | 44.51 | 179.7 | 0.63× | 0.00041 | ok |
| vit_b_16 | fp16_cast | torch_compile | 32 | 22497.9 | 22494.72 | 129.18 | 247.7 | 0.82× | 0.00038 | ok |
| vit_b_16 | fp16_cast | tensorrt | 1 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| vit_b_16 | fp16_cast | tensorrt | 8 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| vit_b_16 | fp16_cast | tensorrt | 32 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| mobilenet_v3_large | fp32 | pytorch_eager | 1 | 0.0 | 15.94 | 14.10 | 70.9 | 1.00× | 0.00000 | ok |
| mobilenet_v3_large | fp32 | pytorch_eager | 8 | 0.0 | 15.94 | 13.64 | 587.0 | 1.00× | 0.00000 | ok |
| mobilenet_v3_large | fp32 | pytorch_eager | 32 | 0.0 | 15.94 | 25.92 | 1234.8 | 1.00× | 0.00000 | ok |
| mobilenet_v3_large | fp32 | onnxruntime | 1 | 1383.0 | 3230.79 | 6.84 | 147.3 | 2.08× | 0.00465 | ok |
| mobilenet_v3_large | fp32 | onnxruntime | 8 | 1383.0 | 3230.79 | 7.61 | 1051.0 | 1.79× | 0.00395 | ok |
| mobilenet_v3_large | fp32 | onnxruntime | 32 | 1383.0 | 3230.79 | 24.54 | 1303.8 | 1.06× | 0.00395 | ok |
| mobilenet_v3_large | fp32 | torch_compile | 1 | 68532.0 | 68528.46 | 7.29 | 137.9 | 1.94× | 0.00000 | ok |
| mobilenet_v3_large | fp32 | torch_compile | 8 | 68532.0 | 68528.46 | 6.62 | 1228.2 | 2.09× | 0.00000 | ok |
| mobilenet_v3_large | fp32 | torch_compile | 32 | 68532.0 | 68528.46 | 20.10 | 1592.4 | 1.29× | 0.00000 | ok |
| mobilenet_v3_large | fp32 | tensorrt | 1 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| mobilenet_v3_large | fp32 | tensorrt | 8 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| mobilenet_v3_large | fp32 | tensorrt | 32 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| mobilenet_v3_large | fp16_cast | pytorch_eager | 1 | 0.0 | 8712.90 | 19.81 | 50.5 | 1.00× | 0.00642 | ok |
| mobilenet_v3_large | fp16_cast | pytorch_eager | 8 | 0.0 | 8712.90 | 18.57 | 432.4 | 1.00× | 0.00685 | ok |
| mobilenet_v3_large | fp16_cast | pytorch_eager | 32 | 0.0 | 8712.90 | 16.63 | 1927.7 | 1.00× | 0.00724 | ok |
| mobilenet_v3_large | fp16_cast | onnxruntime | 1 | 1832.7 | 11568.32 | 6.78 | 149.0 | 2.95× | 0.01042 | ok |
| mobilenet_v3_large | fp16_cast | onnxruntime | 8 | 1832.7 | 11568.32 | 6.58 | 1216.5 | 2.81× | 0.00973 | ok |
| mobilenet_v3_large | fp16_cast | onnxruntime | 32 | 1832.7 | 11568.32 | 14.89 | 2149.3 | 1.11× | 0.01016 | ok |
| mobilenet_v3_large | fp16_cast | torch_compile | 1 | 69302.1 | 69298.81 | 8.32 | 121.0 | 2.40× | 0.00698 | ok |
| mobilenet_v3_large | fp16_cast | torch_compile | 8 | 69302.1 | 69298.81 | 7.16 | 1120.7 | 2.59× | 0.00741 | ok |
| mobilenet_v3_large | fp16_cast | torch_compile | 32 | 69302.1 | 69298.81 | 10.09 | 3171.4 | 1.65× | 0.00768 | ok |
| mobilenet_v3_large | fp16_cast | tensorrt | 1 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| mobilenet_v3_large | fp16_cast | tensorrt | 8 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |
| mobilenet_v3_large | fp16_cast | tensorrt | 32 | — | — | — | — | — | — | TensorRT Python package ('tensorrt') is not installed in this environment |

## Experiment E — Performance Profiling & Optimization

In baseline PIL CPU crop/resize pipeline (8 images x 32 regions = 256 crops on cuda), preprocessing + host-to-device transfer accounted for 60.8% (807.65 ms) of total end-to-end latency (1328.32 ms), vs 36.2% (481.11 ms) for model forward execution.

| Variant | Total (ms) | Preprocess (ms) | Forward (ms) | Regions/s | Speedup | Peak Mem (MiB) | Top-1 Agree vs Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_pil_cpu | 1215.14 ± 81.13 | 749.75 | 433.15 | 211.5 | 1.00× | 388.6 | 100.00% |
| opt_tensor_preprocess | 508.71 ± 5.15 | 60.48 | 428.40 | 503.3 | 2.39× | 403.6 | 95.70% |
| opt_tensor_preprocess_channels_last | 465.31 ± 11.63 | 65.53 | 380.27 | 550.5 | 2.61× | 422.2 | 95.70% |

## Generated Figures

- `fig1_throughput_vs_batch_size.png` (vector sibling: `fig1_throughput_vs_batch_size.svg`)
- `fig2_latency_vs_batch_size.png` (vector sibling: `fig2_latency_vs_batch_size.svg`)
- `fig3_memory_vs_batch_size.png` (vector sibling: `fig3_memory_vs_batch_size.svg`)
- `fig4_precision_vs_agreement.png` (vector sibling: `fig4_precision_vs_agreement.svg`)
- `fig5_backend_speedup.png` (vector sibling: `fig5_backend_speedup.svg`)
- `fig6_region_batching.png` (vector sibling: `fig6_region_batching.svg`)
- `fig7_flip_rate_vs_margin.png` (vector sibling: `fig7_flip_rate_vs_margin.svg`)
- `fig8_pareto_frontier.png` (vector sibling: `fig8_pareto_frontier.svg`)
- `fig9_profiling_ab.png` (vector sibling: `fig9_profiling_ab.svg`)
- `system_architecture.png` (vector sibling: `system_architecture.svg`)
