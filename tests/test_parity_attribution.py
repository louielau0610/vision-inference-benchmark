"""Tests for Phase 2 pairwise numerical parity attribution and 2x2 factorial ablation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vision_bench.batching import (
    RegionInferenceResult,
    RegionPrediction,
    compare_flip_sets,
    verify_region_parity_detailed,
)
from vision_bench.config import ProfilingConfig
from vision_bench.profiling.profiler import run_experiment_e


def _make_fake_result(label: str, logits_arr: np.ndarray) -> RegionInferenceResult:
    preds: list[RegionPrediction] = []
    for i in range(logits_arr.shape[0]):
        row = logits_arr[i]
        shifted = row - np.max(row)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        top1 = int(np.argmax(row))
        preds.append(
            RegionPrediction(
                image_id=f"img_{i // 2}",
                region_id=f"reg_{i}",
                original_index=i,
                top1_class=top1,
                top1_prob=float(probs[top1]),
                logits=row.astype(np.float32),
            )
        )
    return RegionInferenceResult(
        strategy="cross_image",
        predictions=preds,
        rejected=[],
        num_valid_regions=len(preds),
        num_batches_executed=1,
        batch_sizes_executed=[len(preds)],
        oom_retries=0,
        preprocess_ms=1.0,
        inference_ms=1.0,
        total_ms=2.0,
        peak_memory_mb=10.0,
        preprocessing_mode=label,
    )


def test_pairwise_parity_distinguishes_identical_vs_distinct_flip_sets() -> None:
    """Explicitly prove equal flip counts do NOT imply identical flip sets without B vs C check."""
    # 6 regions, 5 classes: base A predicts class 0 for all 6
    base_logits = np.zeros((6, 5), dtype=np.float32)
    base_logits[:, 0] = 3.0
    base_logits[:, 1] = 2.8

    # Candidate B flips regions {0, 1} -> 2 flips
    b_logits = base_logits.copy()
    b_logits[0, 1] = 3.2
    b_logits[1, 1] = 3.2

    # Candidate C_same flips the EXACT same regions {0, 1} -> 2 flips, B vs C_same = 0 flips
    c_same_logits = b_logits.copy()
    c_same_logits[:, 2] += 0.01

    # Candidate C_diff flips DIFFERENT regions {2, 3} -> ALSO 2 flips vs A, but 4 flips vs B!
    c_diff_logits = base_logits.copy()
    c_diff_logits[2, 1] = 3.2
    c_diff_logits[3, 1] = 3.2

    res_a = _make_fake_result("A", base_logits)
    res_b = _make_fake_result("B", b_logits)
    res_c_same = _make_fake_result("C_same", c_same_logits)
    res_c_diff = _make_fake_result("C_diff", c_diff_logits)
    bboxes = {i: (0, 0, 50, 50) for i in range(6)}

    aud_ab = verify_region_parity_detailed(res_a, res_b, "A", "B", bbox_by_index=bboxes)
    aud_ac_same = verify_region_parity_detailed(res_a, res_c_same, "A", "C_same", bbox_by_index=bboxes)
    aud_bc_same = verify_region_parity_detailed(res_b, res_c_same, "B", "C_same", bbox_by_index=bboxes)
    aud_ac_diff = verify_region_parity_detailed(res_a, res_c_diff, "A", "C_diff", bbox_by_index=bboxes)
    aud_bc_diff = verify_region_parity_detailed(res_b, res_c_diff, "B", "C_diff", bbox_by_index=bboxes)

    assert aud_ab.top1_flip_count == 2
    assert aud_ac_same.top1_flip_count == 2
    assert aud_ac_diff.top1_flip_count == 2

    # B vs C_same has 0 flips and identical flip sets vs A
    assert aud_bc_same.top1_flip_count == 0
    cmp_same = compare_flip_sets(aud_ab, aud_ac_same)
    assert cmp_same["identical_flip_set"] is True
    assert cmp_same["jaccard_similarity"] == 1.0

    # B vs C_diff exposes 4 flips and disjoint flip sets despite identical flip counts vs A!
    assert aud_bc_diff.top1_flip_count == 4
    cmp_diff = compare_flip_sets(aud_ab, aud_ac_diff)
    assert cmp_diff["identical_flip_set"] is False
    assert cmp_diff["jaccard_similarity"] == 0.0
    assert len(cmp_diff["only_in_first"]) == 2
    assert len(cmp_diff["only_in_second"]) == 2

    # Traceable per-region flip record fields are populated
    rec = aud_ab.flipped_regions[0]
    assert rec.bbox_xyxy == [0, 0, 50, 50]
    assert rec.ref_top1_class == 0 and rec.cand_top1_class == 1
    assert rec.ref_confidence_margin > 0.0
    assert aud_ab.kl_divergence_mean >= 0.0
    assert aud_ab.logit_rmse > 0.0


def test_experiment_e_separates_profiler_snapshot_from_multitrial_and_runs_pairwise(
    tmp_path: Path,
) -> None:
    cfg = ProfilingConfig(
        enabled=True,
        model="mobilenet_v3_large",
        num_images=2,
        regions_per_image=3,
        max_batch_size=4,
        precision="fp32",
        warmup_trials=1,
        num_trials=2,
        export_chrome_trace=False,
    )
    res = run_experiment_e(
        cfg=cfg,
        device=torch.device("cpu"),
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "out",
        seed=42,
        pretrained=False,
    )
    assert "single_run_profiler_snapshots" in res
    assert "multitrial_benchmark_ablation" in res
    assert "pairwise_parity" in res
    assert "pil_nchw_vs_gpu_nchw" in res["pairwise_parity"]
    assert "input_tensor_diagnostics" in res
    assert res["input_tensor_diagnostics"]["num_regions_compared"] == 6
    assert res["multitrial_benchmark_ablation"][0]["remaining_overhead_ms_mean"] >= 0.0
