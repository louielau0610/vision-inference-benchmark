# Region-Level Vision Workloads (Experiment F2)

## 1. Motivation & Workload Structure

Production region-level vision and vision-language pipelines (such as multi-region retrieval, open-vocabulary object recognition, and training-free region captioning) differ fundamentally from whole-image classification:

1. **Variable region density**: Real scenes contain heterogeneous numbers of bounding boxes per image (4–16+ objects per frame).
2. **Dual-view visual encoding**: High-fidelity region representations combine a **global context view** (pooled from full-image patch tokens) with a **local focal view** (re-encoded from an expanded crop around each bounding box).
3. **Strict ID & ordering invariants**: Reordering or batching crops across regions must preserve exact `(image_id, region_id, original_index)` alignment with zero dropped or swapped predictions.

To evaluate these serving mechanics without coupling the public benchmark to private models or external captioning weights, `vision-inference-benchmark` provides an optional adapter layer under `src/vision_bench/workloads/`:

- `RegionWorkloadAdapter`: Abstract interface supporting single-region sequential execution, shared-image multi-region execution, configurable `crop_batch_size`, precision selection, and strict parity verification (`verify_workload_parity`).
- `SharedImageViTRegionAdapter`: Public two-stage dual-view ViT-B/16 visual encoder performing shared full-image 14×14 patch-grid RoI pooling (`1.0×` per image) paired with batched `1.2×` focal-crop encoding.
- `ExternalRegionCaptionerAdapter`: Optional local wrapper enabling downstream region-captioning engines (exposing `predict()`, `predict_image()`, and batched crop encoding) to run under the exact same latency, memory, ID-ordering, and exact-text parity harness without copying external source code or weights into this repository.

---

## 2. Strict Evidence Boundaries

This repository separates four distinct experimental scopes and does **not** transfer measurements across them:

| Evidence Scope | Experiments | Model / Task | Dataset | Status |
|---|---|---|---|---|
| **Whole-image classification** | A, B, D, F | ResNet-50, MobileNetV3-Large, ViT-B/16 (1000-way ImageNet logits) | Imagenette2-320 (`n=3,925`) & synthetic | Executed on RTX 4060 |
| **Generic region crop batching & profiling** | C, E | ResNet-50, ViT-B/16 independent crop classification | COCO 2017 & Imagenette crops | Executed on RTX 4060 |
| **Dual-view shared-image visual encoding** | F2 | ViT-B/16 shared patch-grid RoI pooling + batched `1.2×` focal crops | 50 real COCO 2017 val images (`505` GT boxes, 4–16/img, mean `10.1`/img) | Executed on RTX 4060 |
| **End-to-end region captioning (memory retrieval + text decoding)** | External via `ExternalRegionCaptionerAdapter` | External VLM decoder + visual-text memory banks | Visual Genome / RefCOCO | Interface & parity unit tests verified; live GPU captioning run **not executed** (external weights not bundled) |

In particular, generic ResNet-50 region-batching speedups from Experiment C (`3.05×`) or Experiment E (`2.78×`) are **not** claims about end-to-end region captioning latency.

---

## 3. Experiment F2 Measured Results (RTX 4060 Laptop GPU, 50 COCO 2017 Scenes)

**Configuration**: `configs/region_workload.yaml` · `ViT-B/16` (`ViT_B_16_Weights.IMAGENET1K_V1`, 86.57M params) · `allow_tf32=False` · `50` real COCO 2017 val images (`505` ground-truth boxes; min `4`, max `16`, mean `10.1` boxes/image; exact historical sample list preserved at `configs/manifests/coco_val2017_f2_historical_50images.json`, v1 fingerprint `b6c0fc46eada2944`; new runs default to cache-independent protocol `coco_val2017_deterministic_v2`) · `K=5` randomized interleaved trials per configuration after warmup.

| Config | Mode | Crop Batch | Precision | Total Latency (ms) | Full-Img Encode (ms) | Focal-Crop Encode (ms) | Pool & Fusion (ms) | Fallback (ms) | Throughput (reg/s) | Speedup vs. Seq | Peak VRAM (MiB) | Mean Feature Cosine | Max L2 Drift |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_sequential_fp32` | Sequential | 1 | FP32 | 16,245.8 ± 89.7 | 8,191.3 | 7,496.4 | 490.9 | 0.0 | 31.1 | 1.00× | 349.3 | 1.000000 | 0.000000 |
| `B_shared_fp32_cb1` | Shared-Img | 1 | FP32 | 8,433.0 ± 625.6 | 868.9 | 7,410.9 | 132.0 | 0.0 | 60.2 | **1.93×** | 349.5 | 1.000000 | 1.05e-7 |
| `C_shared_fp32_cb4` | Shared + Batch | 4 | FP32 | 7,669.2 ± 84.0 | 1,074.3 | 6,436.6 | 140.2 | 0.0 | 65.9 | **2.12×** | 377.2 | 1.000000 | 1.04e-6 |
| `C_shared_fp32_cb8` | Shared + Batch | 8 | FP32 | 7,519.0 ± 60.8 | 1,077.9 | 6,253.3 | 168.7 | 0.0 | 67.2 | **2.16×** | 414.0 | 1.000000 | 1.00e-6 |
| `C_shared_fp32_cb16` | Shared + Batch | 16 | FP32 | 7,283.1 ± 94.6 | 1,072.2 | 6,051.5 | 139.0 | 0.0 | 69.3 | **2.23×** | 487.3 | 1.000000 | 1.21e-6 |
| `D_shared_fp16_amp_cb16` | Shared + Batch | 16 | FP16 AMP | **3,950.8 ± 45.2** | 1,047.7 | **2,743.5** | 139.0 | 0.0 | **127.8** | **4.11×** | **445.8** | 0.999999 | 0.004331 |
| `E_adaptive_view_fp16_cb16` | Adaptive View | 16 | FP16 AMP | 10,385.0 ± 119.3 | 982.6 | 2,923.2 | 138.1 | 6,315.0 | 48.6 | 1.56× | 506.4 | 1.000000 | 1.21e-6 |

All seven configurations passed strict parity audits (`missing_predictions=0`, `extra_predictions=0`, `ordering_exact=True`, `id_mapping_exact=True`).

![Experiment F2 Region Workload Scaling](../assets/fig15_region_workload_scaling.png)

---

## 4. Key Findings & Negative Result Analysis

1. **Shared full-image encoding delivers an immediate `1.93×` speedup with zero memory penalty**:
   Reusing each full-image ViT-B/16 patch grid across all objects in the frame cut full-image encoding from `8,191.3 ms` to `868.9 ms` (`9.43×` reduction, matching the `10.1` mean boxes/image reuse factor) while preserving `cosine = 1.000000` (`max L2 = 1.05e-7`) and identical VRAM (`349.5 MiB` vs `349.3 MiB`).
2. **Batched focal-crop encoding + FP16 AMP reaches `4.11×` end-to-end speedup (`-75.7%` latency)**:
   Batching focal crops (`crop_batch_size=16`) reduced FP32 crop encoding from `7,410.9 ms` to `6,051.5 ms` (`2.23×` cumulative). Enabling `FP16 AMP` further cut crop encoding to `2,743.5 ms` (`4.11×` total, `127.8 regions/sec`, paired 95% CI `[-12,371, -12,203] ms`) while lowering peak VRAM (`445.8 MiB` vs `487.3 MiB` in FP32 `B=16`) and maintaining mean fused-feature cosine `0.9999989` (`min = 0.9999906`).
3. **Why naive adaptive view-disagreement fallback failed (negative result)**:
   Before deploying adaptive fallback in non-classification tasks, the candidate reliability signal must be verified to correlate with actual numerical error. Across all 505 COCO regions:
   - The Spearman rank correlation between `global_local_view_cosine` and FP16-vs-FP32 fused feature L2 drift was **ρ = 0.0143 (`p = 0.748`)** — statistically indistinguishable from zero.
   - Because torchvision ViT-B/16 spatial patch tokens and `[CLS]` tokens occupy different angular subspaces (mean cosine `-0.155`), an uncalibrated threshold of `0.70` triggered **100% fallback (`505/505` regions)**, inflating latency to `10,385.0 ms` — `2.63×` slower than static FP16 AMP and `42.6%` slower than pure FP32 (`7,283.1 ms`) because it executed both passes sequentially.
   - **Takeaway**: For ViT-B/16 dual-view feature encoding, static `FP16 AMP` is already numerically tight (`cos >= 0.99999`, `max L2 = 0.0043`) and strictly dominates uncalibrated fallback. In full training-free region captioning pipelines, adaptive fallback should only be considered after validating a task-native signal (e.g., dual-memory retrieval score margin or autoregressive decoder token margin) against actual caption changes.

---

## 5. Connecting an External Region Captioning Engine Locally

`ExternalRegionCaptionerAdapter` wraps any local captioner object that implements `predict(image, box)` (single-region path) and `predict_image(image, boxes, crop_batch_size=...)` (shared-image batched path):

```python
from vision_bench.workloads import ExternalRegionCaptionerAdapter, verify_workload_parity

adapter = ExternalRegionCaptionerAdapter(local_captioner_instance, device=device)
seq = adapter.run_workload(images_regions, mode="sequential", crop_batch_size=1)
batched = adapter.run_workload(images_regions, mode="shared_batched", crop_batch_size=16)
parity = verify_workload_parity(seq, batched)
assert parity.ordering_exact and parity.id_mapping_exact and parity.missing_predictions == 0
```

See `tests/test_region_workloads.py` for automated unit verification of ID mapping, ordering preservation, heterogeneous box counts, and exact-text parity.
