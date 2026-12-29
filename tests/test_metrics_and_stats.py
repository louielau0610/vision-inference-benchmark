"""Tests for statistical summarization, paired tests, reliability, and Imagenette mapping."""

from __future__ import annotations

import numpy as np
import pytest

from vision_bench.datasets.imagenette import (
    IMAGENETTE_TO_IMAGENET1K,
    verify_imagenette_mapping,
)
from vision_bench.metrics.reliability import compare_logits_and_predictions
from vision_bench.metrics.stats import (
    bootstrap_ci,
    mcnemar_exact_pvalue,
    paired_difference_ci,
    summarize_samples,
    wilson_ci,
)


def test_summarize_samples_and_quantile_warning() -> None:
    samples = [10.0, 10.5, 11.0, 10.2, 10.8]
    summary = summarize_samples(samples, seed=42)
    assert summary.n_samples == 5
    assert pytest.approx(summary.mean, rel=1e-6) == 10.5
    assert summary.ci95_low is not None and summary.ci95_high is not None
    assert summary.ci95_low <= summary.mean <= summary.ci95_high
    assert summary.quantile_warning is not None
    assert "P95" in summary.quantile_warning and "P99" in summary.quantile_warning

    # Reproducibility check
    ci_a = bootstrap_ci(samples, seed=7)
    ci_b = bootstrap_ci(samples, seed=7)
    assert ci_a == ci_b


def test_paired_difference_and_mcnemar() -> None:
    ref = [20.0, 21.0, 19.5, 20.5, 20.0]
    cand = [10.0, 11.0, 9.5, 10.5, 10.0]
    diff = paired_difference_ci(ref, cand, seed=42)
    assert pytest.approx(diff["mean_diff"], abs=1e-6) == -10.0
    assert pytest.approx(diff["relative_change_pct"], abs=1e-4) == -49.50495

    # Exact McNemar: identical accuracy -> p=1.0
    mc_same = mcnemar_exact_pvalue([True, True, False], [True, True, False])
    assert mc_same["p_value"] == 1.0
    assert mc_same["discordant_pairs"] == 0

    # Asymmetric discordant errors (10 vs 0 -> p = 2 * 0.5^10 = 0.001953125)
    ref_ok = [True] * 10 + [False] * 5
    cand_ok = [False] * 10 + [False] * 5
    mc_diff = mcnemar_exact_pvalue(ref_ok, cand_ok)
    assert mc_diff["ref_right_cand_wrong"] == 10
    assert pytest.approx(mc_diff["p_value"], abs=1e-6) == 0.001953125

    lo, hi = wilson_ci(0, 20)
    assert lo == 0.0 and 0.0 < hi < 0.2


def test_reliability_metrics_and_margin_stratification() -> None:
    # Construct 20 samples: 10 low-margin near decision boundary, 10 high-margin confident
    rng = np.random.default_rng(0)
    ref = np.zeros((20, 5), dtype=np.float64)
    # Low-margin samples: top-2 logits very close
    ref[:10, 0] = 2.00
    ref[:10, 1] = 1.98
    # High-margin samples: clear winner
    ref[10:, 0] = 8.0
    ref[10:, 1] = 0.0

    # Identical self-comparison
    same = compare_logits_and_predictions(ref, ref, labels=np.zeros(20, dtype=int), is_real_dataset=True)
    assert same.top1_agreement == 1.0
    assert same.logit_mae == 0.0
    assert same.kl_divergence_mean == 0.0
    assert pytest.approx(same.cosine_similarity_mean, abs=1e-9) == 1.0
    assert same.ref_top1_accuracy == 1.0

    # Small perturbation flips low-margin samples, leaves high-margin samples intact
    cand = ref.copy()
    cand[:10, 1] += 0.05  # crosses 0.02 gap
    cand[10:, :] += rng.normal(0.0, 0.01, size=(10, 5))

    rel = compare_logits_and_predictions(ref, cand, labels=np.zeros(20, dtype=int), is_real_dataset=True)
    assert rel.top1_flip_count == 10
    low_bin = rel.confidence_bins[0]
    high_bin = rel.confidence_bins[-1]
    assert low_bin.flip_rate == 1.0
    assert high_bin.flip_rate == 0.0

    # Synthetic flag strictly suppresses real accuracy reporting
    syn = compare_logits_and_predictions(ref, cand, labels=np.zeros(20, dtype=int), is_real_dataset=False)
    assert syn.ref_top1_accuracy is None
    assert syn.cand_top1_accuracy is None


def test_imagenette_mapping_validation() -> None:
    categories = [f"cls_{i}" for i in range(1000)]
    for _, (idx, name) in IMAGENETTE_TO_IMAGENET1K.items():
        categories[idx] = name
    verify_imagenette_mapping(categories)

    # Corrupt one category -> must fail loudly
    categories[0] = "wrong_label"
    with pytest.raises(ValueError, match="Imagenette mapping mismatch"):
        verify_imagenette_mapping(categories)
